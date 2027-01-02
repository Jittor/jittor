"""Family-owned Torch compatibility installer.

This module contains source moved from the former monolithic installer without
changing the compatibility semantics.
"""
from __future__ import annotations

import atexit
import concurrent.futures
from contextlib import ExitStack
import threading
from dataclasses import dataclass
import glob
import math
import os
import warnings
import pickle

import numpy as np
from jittor._runtime import graph_replay as _graph_replay, step_capture as _step_capture

import jittor as jt

from ..context import registry_for
from ..checkpoint_state import (
    get_optimizer_state_dict, set_optimizer_state_dict,
    get_model_state_dict, set_model_state_dict, get_state_dict, set_state_dict,
)
from .. import checkpoint_io as _checkpoint_io
from .. import checkpoint_metadata as _checkpoint_meta
from ..ddp_comm_hooks import install_ddp_comm_hooks
from ..model_averaging import install_model_averaging
from ..fidelity import Fidelity, register_api_bindings
from ..gradient_task import (
    current_graph_task_id as _current_graph_task_id_state,
    will_engine_execute_node as _will_engine_execute_node_state,
)
from ...diagnostics import EXPECTED, swallowed
from ...transaction import set_env, set_flag
from ... import collectives as _collectives
from jittor.distributed.store import (
    FileStore,
    PrefixStore,
    Store,
    TCPStore,
    rendezvous as _store_rendezvous,
)


from jittor.distributed import process_group as _process_group
from jittor.distributed.process_group import (
    ProcessGroup as _JittorProcessGroup,
    Work as _JittorWork,
)


def _native_distributed_active():
    return _process_group.is_initialized()


def _is_truthy(value):
    return str(value or "").strip().lower() not in ("", "0", "false", "no", "off")


def _backend_matches_active(requested_backend, active_backend):
    requested = str(requested_backend).strip().lower()
    active = str(active_backend).strip().lower()
    if requested == active:
        return True
    if active == "hccl" and requested == "nccl" and getattr(getattr(jt, "compiler", None), "has_acl", 0):
        return True

    device_backends = {}
    for item in requested.split(","):
        device, separator, backend = item.strip().partition(":")
        if not separator or not device.strip() or not backend.strip():
            return False
        device_backends[device.strip()] = backend.strip()

    active_device = {
        "nccl": "cuda",
        "hccl": "npu",
        "gloo": "cpu",
        "mpi": "cpu",
    }.get(active)
    return active_device is not None and device_backends.get(active_device) == active


def _bootstrap_var_all_reduce(self, op="mean"):
    hccl_ops = getattr(jt.compile_extern, "hccl_ops", None)
    if hccl_ops is not None and getattr(getattr(jt, "compiler", None), "has_acl", 0):
        world_size = jt.compile_extern.world_size
        if op not in ("sum", "mean"):
            raise NotImplementedError(
                "Jittor HCCL Var.mpi_all_reduce supports sum and mean only")
        from jittor._core.dtypes import dtype_name as _dtype_name
        if op == "mean" and _dtype_name(self.dtype) == "uint8":
            result = hccl_ops.hccl_all_reduce(self.cast("int32"), "sum", 0)
            return (result // world_size).cast("uint8")
        result = hccl_ops.hccl_all_reduce(self, "sum", 0)
        return result / world_size if op == "mean" else result
    ops = jt.compile_extern.nccl_ops
    world_size = jt.compile_extern.world_size
    if op not in ("sum", "mean"):
        raise NotImplementedError(
            "Jittor NCCL Var.mpi_all_reduce supports sum and mean only")
    result = ops.nccl_all_reduce(self)
    return result / world_size if op == "mean" else result


def _bootstrap_var_all_gather(x, group_id=0):
    return jt.compile_extern.hccl_ops.hccl_all_gather(x, group_id=group_id)


def _bootstrap_var_reduce_scatter(x, op="sum", group_id=0):
    op_name = str(op).lower()
    if op_name != "sum":
        raise NotImplementedError(
            f"Jittor HCCL reduce_scatter only supports op='sum', got {op!r}"
        )
    return jt.compile_extern.hccl_ops.hccl_reduce_scatter(x, group_id=group_id)


def _bootstrap_var_broadcast(self, root=0):
    hccl_ops = getattr(jt.compile_extern, "hccl_ops", None)
    if hccl_ops is not None and getattr(getattr(jt, "compiler", None), "has_acl", 0):
        return hccl_ops.hccl_broadcast(self, int(root), 0)
    ops = jt.compile_extern.nccl_ops
    return ops.nccl_broadcast(self, int(root))


def _clear_stale_rendezvous(rootinfo, rank):
    """Remove a previous run's rendezvous files before rank 0 writes new ones.

    The path is derived from MASTER_ADDR and MASTER_PORT alone, and the store
    behind it is append-only, so a second run on the same port reads the *first*
    run's NCCL unique ids and blocks inside `ncclCommInitRank` until the timeout
    -- a hang, with nothing logged. The port is not always fresh: vLLM-Omni
    picks a deterministic one, so every restart of a served model lands on the
    same file.

    `jittor/distributed/launch.py` already does this for the native launcher,
    where the name carries the launcher's pid and `_cleanup` removes it on the
    way out. This path had neither, which is why deployment scripts carry an
    `rm -f /tmp/jittor-nccl-*` before every run.

    Only rank 0 clears, and only before it creates the store. A rank that
    reaches this before rank 0 does can still read a stale file; that window
    was there before and is not what this closes. What it closes is the common
    case -- a restart where the previous run's files are simply still on disk.
    """
    if int(rank) != 0:
        return
    stale = [rootinfo] + glob.glob(rootinfo + ".pg*") + \
        glob.glob(rootinfo + ".hb*") + glob.glob(rootinfo + ".host_sync*") + \
        glob.glob(rootinfo + ".tmp")
    for path in stale:
        try:
            os.remove(path)
        except FileNotFoundError as exc:
            swallowed("distributed.py clearing stale rendezvous file %s" % path,
                      exc)
        except OSError as error:
            warnings.warn(
                "could not remove the stale rendezvous file %s: %s; a rerun on "
                "this port may hang inside distributed init" % (path, error))
            return
    atexit.register(_clear_stale_rendezvous_atexit, rootinfo)


def _clear_stale_rendezvous_atexit(rootinfo):
    for path in [rootinfo] + glob.glob(rootinfo + ".pg*") + \
            glob.glob(rootinfo + ".hb*") + glob.glob(rootinfo + ".host_sync*") + \
            glob.glob(rootinfo + ".tmp"):
        try:
            os.remove(path)
        except OSError as exc:
            swallowed("distributed.py atexit clearing stale rendezvous file %s"
                      % path, exc)


def _hccl_launch_generation():
    """Return a shared, filename-safe launch/restart generation token if present."""
    parts = []
    for env_name in ("JITTOR_HCCL_RUN_ID", "JITTOR_LAUNCHER_RUN_ID", "TORCHELASTIC_RUN_ID"):
        val = os.environ.get(env_name, "").strip()
        if val:
            parts.append(val)
            break
    else:
        slurm_job = os.environ.get("SLURM_JOB_ID", "").strip()
        if slurm_job:
            parts.append(f"slurm{slurm_job}")
            slurm_step = os.environ.get("SLURM_STEP_ID", "").strip()
            if slurm_step:
                parts.append(f"s{slurm_step}")
            slurm_restart = os.environ.get("SLURM_RESTART_COUNT", "").strip()
            if slurm_restart:
                parts.append(f"r{slurm_restart}")
    if not parts:
        return ""
    restart = os.environ.get("TORCHELASTIC_RESTART_COUNT", "").strip()
    if restart:
        parts.append(f"restart{restart}")
    raw = "-".join(parts)
    return "".join(ch if ch.isalnum() or ch in "_.-" else "_" for ch in raw)


def _sync_hccl_rendezvous_ready(store, rank, rootinfo):
    """Ensure rank 0 has cleared any stale rendezvous file before peers read it.

    ``file_rendezvous.h`` returns as soon as ``rootinfo`` exists with enough
    bytes. When an explicit ``JT_HCCL_ROOTINFO_FILE`` is reused after an
    interrupted run, a peer arriving before rank 0 unlinks the old file would
    otherwise read stale rootinfo. A store-mediated ready barrier closes that
    window without altering the caller's path.
    """
    if store is None:
        return
    import hashlib as _hashlib
    gen = _hccl_launch_generation() or "default"
    digest = _hashlib.sha256(os.path.abspath(rootinfo).encode("utf-8")).hexdigest()[:16]
    ready_key = f"jittor/hccl/rendezvous_ready/{digest}/{gen}"
    if int(rank) == 0:
        store.set(ready_key, "1")
    else:
        store.get(ready_key)


def _resolve_hccl_rootinfo_path(rank, world_size, store=None):
    """Resolve the HCCL rendezvous file path for single- or multi-node runs.

    HCCL's MPI-free bootstrap and subgroup creation exchange rootinfo via
    ``JT_HCCL_ROOTINFO_FILE`` (and ``<rootinfo>.pg<id>``). On multi-node jobs a
    node-local temporary directory would silently hang remote ranks, so require
    an explicit shared path via ``JT_HCCL_ROOTINFO_FILE``,
    ``JITTOR_HCCL_ROOT_INFO_DIR``, or ``JITTOR_DIST_RENDEZVOUS_DIR``.
    """
    import tempfile as _tempfile
    import uuid as _uuid

    rank = int(rank)
    world_size = int(world_size)
    gen = _hccl_launch_generation()
    if store is None and world_size > 1 and not gen:
        raise RuntimeError(
            "storeless multi-rank Jittor HCCL bootstrap requires a launch-unique "
            "generation env var (JITTOR_HCCL_RUN_ID, JITTOR_LAUNCHER_RUN_ID, "
            "TORCHELASTIC_RUN_ID, or SLURM_JOB_ID) or a distributed store to avoid "
            "reading stale rootinfo files across restarts"
        )
    rootinfo = os.environ.get("JT_HCCL_ROOTINFO_FILE", "").strip()
    if rootinfo:
        if store is None and gen:
            rootinfo = f"{rootinfo}.{gen}"
        parent = os.path.dirname(rootinfo)
        if parent:
            os.makedirs(parent, exist_ok=True)
        return rootinfo

    local_rank_env = int(os.environ.get("LOCAL_RANK", os.environ.get("JT_HCCL_LOCAL_RANK", 0)))
    local_world_size = int(os.environ.get(
        "LOCAL_WORLD_SIZE",
        os.environ.get(
            "JT_HCCL_LOCAL_WORLD_SIZE",
            os.environ.get("RAY_LOCAL_WORLD_SIZE", world_size),
        ),
    ))
    local_world_size = _process_group._local_world_size(
        local_rank_env, local_world_size, world_size)
    nnodes = int(os.environ.get("NNODES", "1") or "1")
    node_rank = int(os.environ.get("NODE_RANK", "0") or "0")
    is_multi_node = (local_world_size != world_size) or (nnodes > 1) or (node_rank > 0)

    explicit_rendezvous_dir = (
        os.environ.get("JITTOR_HCCL_ROOT_INFO_DIR", "").strip()
        or os.environ.get("JITTOR_DIST_RENDEZVOUS_DIR", "").strip()
    )
    if is_multi_node and not explicit_rendezvous_dir:
        raise RuntimeError(
            "multi-node Jittor HCCL requires JT_HCCL_ROOTINFO_FILE, "
            "JITTOR_HCCL_ROOT_INFO_DIR, or JITTOR_DIST_RENDEZVOUS_DIR on shared storage"
        )

    address = os.environ.get("MASTER_ADDR", "localhost")
    port = os.environ.get("MASTER_PORT", "default")
    addr_key = "".join(
        ch if ch.isalnum() or ch in "_.-" else "_"
        for ch in f"{address}-{port}"
    )

    if store is not None:
        store_key = f"jittor/hccl/rootinfo_path/{addr_key}/{gen or 'default'}"
        if rank == 0:
            rendezvous_dir = explicit_rendezvous_dir or os.environ.get("TMPDIR", "").strip() or _tempfile.gettempdir()
            os.makedirs(rendezvous_dir, exist_ok=True)
            suffix = f"{gen}-{_uuid.uuid4().hex}" if gen else _uuid.uuid4().hex
            rootinfo = os.path.join(
                rendezvous_dir, f"jittor-hccl-{addr_key}-{suffix}.bin"
            )
            store.set(store_key, rootinfo)
        else:
            raw_path = store.get(store_key)
            rootinfo = (
                raw_path.decode("utf-8")
                if isinstance(raw_path, (bytes, bytearray))
                else str(raw_path)
            )
            parent = os.path.dirname(rootinfo)
            if parent:
                os.makedirs(parent, exist_ok=True)
        return rootinfo

    rendezvous_dir = explicit_rendezvous_dir or os.environ.get("TMPDIR", "").strip() or _tempfile.gettempdir()
    os.makedirs(rendezvous_dir, exist_ok=True)
    stem = f"jittor-hccl-{addr_key}-{gen}" if gen else f"jittor-hccl-{addr_key}"
    return os.path.join(rendezvous_dir, f"{stem}.bin")


def _bootstrap_hccl_distributed(rank, world_size, store=None, *,
                                explicit_device_index=None):
    rank = int(rank)
    world_size = int(world_size)
    rootinfo = _resolve_hccl_rootinfo_path(rank, world_size, store=store)
    _clear_stale_rendezvous(rootinfo, rank)
    _sync_hccl_rendezvous_ready(store, rank, rootinfo)
    visible_count = int(jt.get_device_count()) if callable(getattr(jt, "get_device_count", None)) else 0
    if explicit_device_index is not None:
        local_rank = int(explicit_device_index)
    elif visible_count == 1:
        local_rank = 0
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("JT_HCCL_LOCAL_RANK", rank)))
    if visible_count > 0:
        local_rank = local_rank % visible_count
    set_env("JT_HCCL_WORLD_SIZE", world_size)
    set_env("JT_HCCL_RANK", rank)
    set_env("JT_HCCL_LOCAL_RANK", local_rank)
    set_env("JT_HCCL_ROOTINFO_FILE", rootinfo)
    if not os.environ.get("HCCL_OP_EXPANSION_MODE"):
        set_env("HCCL_OP_EXPANSION_MODE", "AIV")
    if not os.environ.get("HCCL_BUFFSIZE"):
        set_env("HCCL_BUFFSIZE", "256")
    set_env("use_mpi", "0")
    set_flag(jt.flags, "use_cuda", 1)
    jt.set_device(local_rank)
    jt.sync_all(True)
    jt.compile_extern._jt_hccl_no_mpi = True
    jt.compile_extern.setup_hccl(no_mpi=True)
    hccl_mod = jt.compile_extern.get_library("hccl")
    with jt.compile_extern.lock.unlock_scope():
        hccl_mod.hccl_init()
    jt.compile_extern.rank = rank
    jt.compile_extern.world_size = world_size
    jt.compile_extern.in_mpi = True
    jt.core.Var.mpi_all_reduce = _bootstrap_var_all_reduce
    jt.core.Var.mpi_broadcast = _bootstrap_var_broadcast
    jt.core.Var.mpi_all_gather = _bootstrap_var_all_gather
    jt.core.Var.mpi_reduce_scatter = _bootstrap_var_reduce_scatter
    return True


def _bootstrap_native_distributed(rank, world_size, backend=None, store=None, *,
                                  explicit_device_index=None):
    if not _is_truthy(os.environ.get("JITTOR_TORCH_DISTRIBUTED_AUTO_INIT")):
        return False
    backend_name = str(backend or "nccl").lower()
    if getattr(getattr(jt, "compiler", None), "has_acl", 0) and (
        "nccl" in backend_name or "hccl" in backend_name
    ):
        return _bootstrap_hccl_distributed(
            rank, world_size, store=store, explicit_device_index=explicit_device_index
        )

    if "nccl" not in backend_name:
        raise NotImplementedError(
            "Jittor dynamic torch.distributed bootstrap currently supports NCCL only"
        )
    if not getattr(jt, "has_cuda", False):
        raise RuntimeError("Jittor dynamic NCCL bootstrap requires CUDA or ROCm")

    rank = int(rank)
    world_size = int(world_size)
    local_world_size = int(os.environ.get(
        "LOCAL_WORLD_SIZE", os.environ.get("RAY_LOCAL_WORLD_SIZE", world_size)))
    local_world_size = _process_group._local_world_size(
        int(os.environ.get("LOCAL_RANK", 0)), local_world_size, world_size)
    rootinfo = os.environ.get("JT_NCCL_ROOTINFO_FILE", "").strip()
    # Derived even when a store is in hand. The store carries the *world*
    # communicator's unique id, but `nccl_create_process_group` exchanges every
    # sub-group's id through a file named after this path
    # (`<rootinfo>.pg<group_id>`), and `torch.distributed.new_group` -- which
    # vLLM-Omni's GroupCoordinator calls for the world group itself -- dies with
    # "NCCL process groups require JT_NCCL_ROOTINFO_FILE in MPI-free mode"
    # without it. A caller-supplied store therefore does not make the path
    # unnecessary.
    if not rootinfo:
        explicit_rendezvous_dir = os.environ.get(
            "JITTOR_DIST_RENDEZVOUS_DIR", "").strip()
        if local_world_size != world_size and not explicit_rendezvous_dir:
            raise RuntimeError(
                "multi-node Jittor NCCL requires JT_NCCL_ROOTINFO_FILE or "
                "JITTOR_DIST_RENDEZVOUS_DIR on shared storage"
            )
        rendezvous_dir = explicit_rendezvous_dir or "/tmp"
        os.makedirs(rendezvous_dir, exist_ok=True)
        address = os.environ.get("MASTER_ADDR", "localhost")
        port = os.environ.get("MASTER_PORT", "default")
        key = "{}-{}".format(address, port)
        key = "".join(char if char.isalnum() or char in "_.-" else "_"
                      for char in key)
        rootinfo = os.path.join(
            rendezvous_dir, "jittor-nccl-{}.bin".format(key))

    # Outside the `if not rootinfo` above on purpose. It used to live inside,
    # so an explicitly set JT_NCCL_ROOTINFO_FILE got neither the startup clear
    # nor the atexit registration: even a clean shutdown left its rendezvous
    # files on disk, and the next run read the previous run's NCCL ids. The
    # path being operator-supplied does not make it less of a rendezvous
    # artifact. Still rank 0 only, and still before rank 0 creates the store.
    _clear_stale_rendezvous(rootinfo, rank)

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if getattr(getattr(jt, "compiler", None), "has_rocm", False):
        visible_devices = os.environ.get("HIP_VISIBLE_DEVICES", visible_devices)
    visible = [item for item in visible_devices.split(",") if item.strip()]
    visible_count = len(visible) if visible else (
        int(jt.get_device_count()) if callable(getattr(jt, "get_device_count", None)) else 0
    )
    if explicit_device_index is not None:
        local_rank = int(explicit_device_index)
    elif visible_count == 1:
        local_rank = 0
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("JT_NCCL_LOCAL_RANK", rank)))
    set_env("JT_NCCL_WORLD_SIZE", world_size)
    set_env("JT_NCCL_RANK", rank)
    set_env("JT_NCCL_LOCAL_RANK", local_rank)
    if rootinfo:
        set_env("JT_NCCL_ROOTINFO_FILE", rootinfo)
    set_env("use_nccl", "1")
    set_env("use_mpi", "0")

    set_flag(jt.flags, "use_cuda", 1)
    preselected = (
        bool(get_install_context(jt).state.get("cuda_device_selected"))
        or (callable(getattr(jt, "current_device", None)) and int(jt.current_device()) > 0)
    )
    if explicit_device_index is None and not preselected and visible_count > 1:
        jt.set_device(local_rank % visible_count)
    # An external launcher may choose a different GPU before its first
    # CUDA collective. Keep the eager path for a single visible device or
    # an explicit `device_id`.
    if visible_count > 1 and explicit_device_index is None:
        jt.compile_extern.setup_nccl(store=store, defer_device=True)
    else:
        jt.compile_extern.setup_nccl(store=store)
    ops = getattr(jt.compile_extern, "nccl_ops", None)
    if ops is None:
        raise RuntimeError("Jittor NCCL setup did not publish collective ops")

    # compile_extern is the single owner; jt.rank / jt.world_size / jt.in_mpi
    # read through to it. Assigning them here as well used to create a second
    # copy that then had to be kept in sync by hand. 6.B15.
    jt.compile_extern.rank = rank
    jt.compile_extern.world_size = world_size
    jt.compile_extern.in_mpi = True



    jt.core.Var.mpi_all_reduce = _bootstrap_var_all_reduce
    jt.core.Var.mpi_broadcast = _bootstrap_var_broadcast
    return True


def _distributed_rank():
    return _process_group.get_rank()


def _distributed_world_size():
    return _process_group.get_world_size()


def _resolve_barrier_device_index(device_ids=None):
    if device_ids is None:
        return None
    dev = device_ids[0] if isinstance(device_ids, (list, tuple)) else device_ids
    if isinstance(dev, int):
        return dev
    if dev is not None:
        dev_obj = get_install_context(jt).target_namespace.device(dev)
        if dev_obj.type == "cuda" and dev_obj.index is not None:
            return int(dev_obj.index)
    return None


_NON_GROUP_MEMBER = -100


def _group_size(group):
    if group == _NON_GROUP_MEMBER:
        return -1
    if group is None:
        return _distributed_world_size()
    size = getattr(group, "size", None)
    return int(size() if callable(size) else size or 1)


_UNINIT_PG_MSG = (
    "Default process group has not been initialized, please make sure to call init_process_group."
)


def _is_world_registered(_context=None):
    if _context is None:
        _context = get_install_context(jt).state["distributed_api"]
    world_group = _context["world_group"]
    return bool(
        _context["state"]["initialized"]
        or _native_distributed_active()
        or world_group in _context["pg_map"]
    )


def _require_default_group(_context=None):
    if _context is None:
        _context = get_install_context(jt).state["distributed_api"]
    world_group = _context["world_group"]
    if getattr(world_group, "_compat_destroyed", False):
        raise RuntimeError(
            "Default process group was destroyed; call init_process_group again"
        )
    if not _is_world_registered(_context):
        raise ValueError(_UNINIT_PG_MSG)
    return world_group


def _require_supported_group(group, allow_subgroup=False, allow_nonmember=False):
    _context = get_install_context(jt).state["distributed_api"]
    world_group = _context["world_group"]
    if group is None:
        _require_default_group(_context)
    elif getattr(world_group, "_compat_destroyed", False):
        raise RuntimeError(
            "Default process group was destroyed; call init_process_group again")
    if group == _NON_GROUP_MEMBER:
        return 0
    if group is not None and group not in _context["pg_map"]:
        raise RuntimeError("process group is not registered or was destroyed")
    if allow_nonmember and group is not None and _get_rank(group) < 0:
        return 0
    size = _group_size(group)
    if not allow_subgroup and size not in (1, _distributed_world_size()):
        raise NotImplementedError(
            "Jittor torch.distributed currently supports only WORLD and singleton groups"
        )
    return size


def _opaque_for_graph_replay(name):
    """Tell a running replay capture that this collective cannot be replayed.

    A collective is opaque to graph capture: it synchronizes peers, and the
    result is written back in place with ``_copy_into``, which needs both
    buffers allocated *now*.  Inside a capture the pending graph is not
    executed, so the destination of the write is unallocated and the copy
    fails with "``_copy_into`` needs an allocated tensor" (observed on the
    MiniMax-H3 text encoder's vocab-parallel embedding on a second request:
    the first run captured the encoder, the replay of the second request hit
    the all-reduce).  Marking the capture refused makes the encoder run
    eagerly, which is what actually happens across ranks anyway.
    """
    from jittor._runtime.graph_replay import graph_replay_barrier
    graph_replay_barrier(name + " is a host-visible collective")


def _copy_tensor(dst, src):
    # Collective output buffers are mutated, never rebound: Parameters and
    # detached aliases may share their allocation (for example ZeRO's flat
    # bf16 model buffer). Keep that allocation through the native copy owner.
    # A reduction may write into a leaf gradient buffer, so the storage copy
    # must not create an autograd in-place operation.
    with jt.no_grad():
        if isinstance(dst, jt.Var):
            contiguous = dst._storage_is_contiguous()
            # Publish pending readers of strided views before the write.
            # A dense CUDA copy only needs to resolve its own readers.
            capturing = (_step_capture.active() or _step_capture.tracing()
                         or getattr(_graph_replay._capture_state, "stack", ()))
            if not contiguous or dst.placement_backend != 1 or capturing:
                jt.sync_all()
            # Even a contiguous destination can be a materialized view,
            # or have a logical sibling with its own allocation. Refresh
            # the family together, as copy_ does, outside graph capture.
            if not capturing and dst._copy_view_into(src):
                return
            if not contiguous and not dst._storage_view_is_physical():
                dst.update(src)
                return
            try:
                dst._copy_into(src)
            except jt.JittorError as exc:
                # A replay capture never runs the pending graph, so ``dst``
                # can still be unallocated and ``_copy_into`` refuses.  The
                # collective has already marked the capture opaque, so the
                # eager call -- where ``dst`` does have its buffer -- is what
                # supplies the returned value; rebinding here just lets the
                # traced call finish instead of raising through capture.
                if (not getattr(_graph_replay._capture_state, "stack", ())
                        or "needs an allocated tensor" not in str(exc)):
                    raise
                dst.update(src)
        elif hasattr(dst, "update"):
            dst.update(src)
        elif hasattr(dst, "assign"):
            dst.assign(src)
        else:
            dst[:] = src


def _sync_collective(value):
    """Force an already-expressed collective to actually run.

    Jittor is lazy: `mpi_broadcast`/`mpi_all_reduce` express the operation and
    the NCCL call happens whenever something later forces a flush. Inside one
    process that is free; across a process group it is not, because the order
    collectives are *issued* in is a contract between peers and no single
    process's scheduler can see it.

    Measured: MiniMax-H3 ref2va on four TP ranks deadlocked with three ranks
    inside `_encode_visual_conditions` and one still inside `encode_prompt`,
    both in `_broadcast_tensor`'s `.tolist()`. Rank 0 carries the real tensor
    and so has a different op graph from its peers; its flush ran one
    collective while theirs had already run that one and started the next, and
    the two NCCL calls no longer matched. Twenty minutes apart the stacks were
    identical. Under PyTorch the same code is safe because a synchronous
    collective has been issued by the time it returns.

    So a synchronous collective syncs here, which is what `async_op=False`
    promises. `_barrier` already did this; nothing else did.
    """
    for item in (value if isinstance(value, (list, tuple)) else (value,)):
        sync = getattr(item, "sync", None)
        if callable(sync):
            sync()


def _work(value=None, *, pending=None, native=None, source=None):
    """Keep the native Work owner, with Torch's boolean wait and list result."""
    result = [] if value is None else [value]
    if isinstance(value, (list, tuple)):
        result = list(value)
    return _JittorWork(True, result=result, pending=pending, native=native,
                       source=source, future=Future())


def _gloo_comm(group):
    active = _require_default_group() if group is None else group
    return getattr(active, "_gloo_comm", None)


def _async_gloo(comm, output, operation, tensor, *args):
    # Materialize the buffers on the caller thread. Worker threads only touch
    # the CPU ndarray views and sockets, never Jittor's lazy graph.
    jt.sync_all()
    src = tensor.detach().numpy()
    if args == ("mean",) and src.dtype == np.uint8:
        # Match the synchronous Gloo path: widen before summing uint8.
        src = src.astype(np.int32)
    targets = output if isinstance(output, (list, tuple)) else [output]
    views = [dst.detach().numpy() for dst in targets]

    def run():
        result = operation(src, *args).reshape(len(views), -1)
        for view, chunk in zip(views, result):
            np.copyto(view, chunk.reshape(view.shape), casting="unsafe")

    return _work(output, pending=comm.submit_collective(run))


def _collective_result(value, async_op, issued=False):
    """`issued` says a collective was actually expressed and must be flushed.

    Passed False on the paths that short-circuit -- a single-member group, an
    out-of-group rank -- so those keep costing nothing.
    """
    if async_op:
        return _work(value)
    if issued:
        _sync_collective(value)
    return None


def _reduce_name(op, reduce_op):
    if type(op) is not int:
        raise TypeError("Expected op to be a torch.distributed.ReduceOp")
    if op == reduce_op.SUM:
        return "sum"
    if op in (reduce_op.MEAN, reduce_op.AVG):
        return "mean"
    if op == reduce_op.MAX:
        return "max"
    if op == reduce_op.MIN:
        return "min"
    if op == reduce_op.PRODUCT:
        return "product"
    if op == reduce_op.BAND:
        return "band"
    if op == reduce_op.BOR:
        return "bor"
    if op == reduce_op.BXOR:
        return "bxor"
    raise TypeError("Expected op to be a supported torch.distributed.ReduceOp")


def _check_bitwise_dtype(operation, dtype):
    if operation in ("band", "bor", "bxor") and not (
            dtype == "bool" or dtype.startswith(("int", "uint"))):
        raise RuntimeError(f"Cannot use ReduceOp.{operation.upper()} with non-integral dtype")


def _native_all_gather_flat(tensor, group=None):
    flat = tensor.reshape((-1,))
    if group is not None or (_process_group.is_initialized() and _process_group.get_backend() == "hccl"):
        return _process_group.all_gather(flat, group=group)
    return _collectives._all_gather_shards(flat)


# Bound temporary Jittor buffers while object collectives carry large FULL
# model state dictionaries. Payload lengths use int64, so the serialized size
# itself is not limited by the int32 element buffers used for byte transport.
_OBJECT_COLLECTIVE_CHUNK_BYTES = 64 * 1024 * 1024


def _encode_object_length(length):
    return np.asarray([length], dtype=np.uint64).view(np.int32)


def _decode_object_lengths(words, size):
    words = np.asarray(words, dtype=np.int32).reshape(size, 2).view(np.uint32)
    return (words[:, 0].astype(np.uint64)
            | (words[:, 1].astype(np.uint64) << np.uint64(32)))


def _native_all_gather_object(object_list, obj, group=None):
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return None
    if size == 1:
        object_list[0] = obj
        return None

    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    # Jittor's NCCL path can corrupt int64 values gathered as a tiny tensor
    # (the 2.52 GB Swift checkpoint length arrived negative). Transport each
    # uint64 length as two int32 words, whose byte patterns NCCL preserves.
    local_words = _encode_object_length(len(payload))
    with _process_group._nccl_comm_device_scope():
        lengths = _decode_object_lengths(
            _native_all_gather_flat(jt.array(local_words), group=group).numpy(), size
        )
        max_length = int(lengths.max()) if lengths.size else 0
        chunk_bytes = int(_OBJECT_COLLECTIVE_CHUNK_BYTES)
        if chunk_bytes <= 0:
            raise ValueError("object collective chunk size must be positive")
        received = [bytearray(int(length)) for length in lengths]
        for offset in range(0, max_length, chunk_bytes):
            width = min(chunk_bytes, max_length - offset)
            # Pack four bytes per word. Only the final word needs padding,
            # even for an odd chunk size or unequal payload lengths.
            words = (width + 3) // 4
            encoded = np.zeros(words, dtype=np.int32)
            chunk = memoryview(payload)[offset:offset + width]
            encoded.view(np.uint8)[:len(chunk)] = np.frombuffer(chunk, dtype=np.uint8)
            gathered = np.asarray(
                _native_all_gather_flat(jt.array(encoded), group=group).numpy(),
                dtype=np.int32,
            ).reshape(size, words).view(np.uint8)
            for rank, length in enumerate(lengths):
                count = min(width, max(0, int(length) - offset))
                if count:
                    received[rank][offset:offset + count] = gathered[
                        rank, :count].tobytes()
    for rank, length in enumerate(lengths):
        object_list[rank] = pickle.loads(received[rank])
    return None


def _install_fsdp2_distributed(dist, torch_module=None, registry=None):
    """Install the FSDP2/DTensor compatibility surface.

    THE one place below fsdp2 that may name it. Everything else that needs
    FSDP-aware behaviour -- Tensor.backward, optimizer step/zero_grad,
    Module.__call__, the distributed state dict -- goes through
    ``jittor.compat.fsdp_hooks`` instead, so that the dependency runs one way
    (``core -> tensor -> nn/optim -> distributed -> fsdp``).

    This edge stays because it is composition, not use: installing
    ``torch.distributed`` is precisely when the FSDP2 surface has to be hung
    off it, and the objects it needs (``dist``, the torch module, the install
    registry) exist only here. It runs once, at install time, off any hot path.
    ``tests/structure/test_compat_layering.py`` allows exactly this one and
    fails on a second.
    """
    from jittor.compat.fsdp2 import installer as _fsdp2_installer
    return _fsdp2_installer.install_with_registry(
        dist, torch_module, registry=registry
    )

from ..context import get_install_context
from types import MappingProxyType
import types as _types
import datetime as _datetime_c10d


_KNOWN_C10D_BACKENDS = frozenset(
    ("gloo", "nccl", "mpi", "hccl", "ucc", "xccl", "undefined")
)


def _validate_torch_backend(backend, check_availability=True):
    if backend is None:
        return "undefined"
    raw = str(backend).strip()
    if not raw or raw.lower() == "undefined":
        return "undefined"
    if "," in raw:
        parts = [p.strip() for p in raw.split(",")]
        for part in parts:
            dev, sep, bk = part.partition(":")
            if not sep or not dev.strip() or not bk.strip():
                raise AssertionError(f"Unknown c10d backend type {raw.upper()}")
            bk_low = bk.strip().lower()
            if bk_low not in _KNOWN_C10D_BACKENDS:
                raise AssertionError(f"Unknown backend type {bk.strip()}")
        return raw.lower()
    if ":" in raw:
        dev, sep, bk = raw.partition(":")
        if not dev.strip() or not bk.strip():
            raise AssertionError(f"Unknown backend type {raw}")
        name = bk.strip().lower()
        if name not in _KNOWN_C10D_BACKENDS:
            raise AssertionError(f"Unknown backend type {bk.strip()}")
    else:
        name = raw.lower()
        if name not in _KNOWN_C10D_BACKENDS:
            raise AssertionError(f"Unknown backend type {raw}")
    if check_availability and not _native_distributed_active():
        if name == "mpi" and not _api_dist_is_mpi_available():
            raise RuntimeError(
                "Distributed package doesn't have MPI built in. MPI is only "
                "included if you build PyTorch from source on a host that has "
                "MPI installed."
            )
        if name == "nccl":
            target_ns = get_install_context(jt).target_namespace
            cuda_mod = getattr(target_ns, "cuda", None)
            has_gpu = (
                bool(cuda_mod.is_available())
                if cuda_mod is not None and hasattr(cuda_mod, "is_available")
                else bool(getattr(jt, "has_cuda", False))
            )
            if not has_gpu:
                raise ValueError(
                    "ProcessGroupNCCL is only supported with GPUs, no GPUs found!"
                )
    return name if ":" not in raw else raw.lower()


def _validate_active_backend(world_group, backend_name):
    """Verify an explicit backend matches the active native communicator."""
    active_backend = world_group._get_backend_name()
    if backend_name is not None and not _backend_matches_active(
        backend_name, active_backend
    ):
        raise RuntimeError(
            "requested torch.distributed backend {} does not match "
            "active Jittor backend {}".format(
                backend_name, active_backend))
    return active_backend


def _resolve_env_init_method(init_method, rank_arg, world_arg):
    """Resolve an ``env://`` init_method for an active/owned native runtime without opening a store."""
    from urllib.parse import parse_qs, urlparse
    parsed = urlparse(str(init_method))
    if parsed.scheme != "env":
        return None
    query = parse_qs(parsed.query)
    if rank_arg is not None and int(rank_arg) != -1:
        resolved_rank = int(rank_arg)
    else:
        resolved_rank = _extract_rdv_int(None, query.get("rank"), "RANK")
        if resolved_rank is None:
            resolved_rank = _distributed_rank()
    if world_arg is not None and int(world_arg) != -1:
        resolved_world = int(world_arg)
    else:
        resolved_world = _extract_rdv_int(None, query.get("world_size"), "WORLD_SIZE")
        if resolved_world is None:
            resolved_world = _distributed_world_size()
    return resolved_rank, resolved_world, bool(query.get("rank"))


def _register_world(context, store, backend_name=None):
    state = context["state"]
    world = context["world_group"]
    state["initialized"] = True
    state["explicit_init"] = True
    state["store"] = store
    world._compat_destroyed = False
    world._compat_destroyed_backend = None
    if backend_name is not None:
        if hasattr(world, "_backend_kind"):
            world._backend_kind = backend_name
        _process_group._STATE["backend"] = backend_name
    effective_backend = (
        backend_name
        if backend_name is not None
        else world._get_backend_name()
    )
    context["pg_map"][world] = (effective_backend,)
    dist_mod = context.get("dist")
    if dist_mod is not None:
        if hasattr(dist_mod, "GroupMember"):
            dist_mod.GroupMember.WORLD = world
        if hasattr(dist_mod, "group"):
            dist_mod.group.WORLD = world


def _init_process_group(*args, **kwargs):
    _context = get_install_context(jt).state["distributed_api"]
    state = _context['state']
    if state.get("explicit_init", state["initialized"]):
        raise ValueError("trying to initialize the default process group twice!")
    world_group = _context['world_group']
    rank_arg = kwargs.get("rank", args[4] if len(args) > 4 else -1)
    world_arg = kwargs.get("world_size", args[3] if len(args) > 3 else -1)
    init_method = kwargs.get(
        "init_method", args[1] if len(args) > 1 else None
    )
    store = kwargs.get("store", args[5] if len(args) > 5 else None)
    if store is not None and init_method is not None:
        raise ValueError("init_process_group accepts store or init_method, not both")
    backend = kwargs.get("backend", args[0] if args else None)
    validated_backend = _validate_torch_backend(backend)
    backend_name = str(backend).lower() if backend is not None else None
    gloo_requested = _process_group._is_gloo_request(backend_name)
    owned_backend = getattr(world_group, "_compat_destroyed_backend", None)
    native_active = _native_distributed_active()
    if (owned_backend is not None and backend_name is not None
            and not _backend_matches_active(backend_name, owned_backend)):
        raise RuntimeError(
            "cannot switch distributed backend from {} to {} while the "
            "launcher communicator remains process-owned".format(
                owned_backend, backend_name))
    if native_active:
        _validate_active_backend(world_group, backend_name)
    created_store = False
    has_explicit_rank = rank_arg is not None and int(rank_arg) != -1
    has_explicit_world = world_arg is not None and int(world_arg) != -1
    explicit_rank = has_explicit_rank
    env_adopted = (
        _resolve_env_init_method(init_method, rank_arg, world_arg)
        if (init_method is not None and (native_active or owned_backend is not None))
        else None
    )
    if env_adopted is not None:
        requested_rank, requested_world_size, query_has_rank = env_adopted
        explicit_rank = explicit_rank or query_has_rank
    elif init_method is not None:
        store, requested_rank, requested_world_size = next(
            _rendezvous(
                init_method, rank=rank_arg, world_size=world_arg,
                timeout=kwargs.get("timeout"),
            )
        )
        created_store = store is not None
        explicit_rank = True
    elif (store is None and not native_active
          and owned_backend is None and gloo_requested):
        store, requested_rank, requested_world_size = next(
            _rendezvous(
                "env://", rank=rank_arg, world_size=world_arg,
                timeout=kwargs.get("timeout"),
            )
        )
        created_store = store is not None
    else:
        if has_explicit_world:
            requested_world_size = int(world_arg)
        elif "WORLD_SIZE" in os.environ:
            requested_world_size = int(os.environ["WORLD_SIZE"])
        elif native_active or owned_backend is not None:
            requested_world_size = _distributed_world_size()
        else:
            requested_world_size = 1
        if has_explicit_rank:
            requested_rank = int(rank_arg)
        elif "RANK" in os.environ:
            requested_rank = int(os.environ["RANK"])
        elif native_active or owned_backend is not None:
            requested_rank = _distributed_rank()
        else:
            requested_rank = 0
    registered = False
    try:
        if owned_backend is not None:
            _process_group.init_process_group(
                backend=owned_backend, store=store, init_method=None,
                rank=requested_rank, world_size=requested_world_size,
                timeout=kwargs.get("timeout"),
            )
            validated_backend = owned_backend
        if gloo_requested and not _native_distributed_active():
            _process_group.init_process_group(
                backend="gloo",
                store=store,
                init_method=None,
                rank=requested_rank,
                world_size=requested_world_size,
                timeout=kwargs.get("timeout"),
            )
            _register_world(_context, _process_group.get_default_store(), "gloo")
            registered = True
            return None
        timeout = kwargs.get("timeout", args[2] if len(args) > 2 else None)
        device_id = kwargs.get("device_id", args[8] if len(args) > 8 else None)
        explicit_device_index = None
        if device_id is not None:
            target_ns = get_install_context(jt).target_namespace
            dev_obj = target_ns.device(device_id)
            if dev_obj.type == "cuda" and dev_obj.index is not None:
                target_ns.cuda.set_device(dev_obj)
                explicit_device_index = int(dev_obj.index)
        bootstrapped = False
        if requested_world_size > 1 and not _native_distributed_active():
            bootstrapped = _bootstrap_native_distributed(
                requested_rank, requested_world_size, backend=backend,
                store=store, explicit_device_index=explicit_device_index,
            )
        if requested_world_size > 1 and not _native_distributed_active():
            raise RuntimeError(
                "multi-rank torch.distributed requires launching Jittor with "
                "jittor.distributed.launch or explicit dynamic bootstrap"
            )
        final_backend = validated_backend
        if _native_distributed_active():
            active_backend = _validate_active_backend(world_group, backend_name)
            if requested_world_size not in (1, _distributed_world_size()):
                raise RuntimeError("torch/Jittor distributed world-size mismatch")
            if explicit_rank and requested_rank != _distributed_rank():
                raise RuntimeError("torch/Jittor distributed rank mismatch")
            if active_backend and active_backend != "undefined":
                final_backend = active_backend
        else:
            _process_group._STATE.update({
                "initialized": True,
                "destroyed": False,
                "backend": final_backend,
                "rank": requested_rank,
                "world_size": requested_world_size,
                "store": store,
            })
        _register_world(_context, store, final_backend)
        registered = True
        state.pop("nccl_barrier", None)
        state.pop("nccl_barrier_sequence", None)
        if bootstrapped and store is not None and _api_dist_get_backend() == "nccl":
            uid = store.get(jt.compile_extern.NCCL_WORLD_UNIQUE_ID_KEY)
            barrier_store = PrefixStore("jittor/torch/nccl/barrier/" + bytes(uid).hex(), store)
            state["nccl_barrier"] = (barrier_store, timeout)
            state["nccl_barrier_sequence"] = 0
        return None
    finally:
        if created_store and not registered and store is not None:
            close = getattr(store, "close", None)
            if callable(close):
                try:
                    close()
                except (OSError, RuntimeError) as close_exc:
                    swallowed(
                        "torch/installers/distributed.py _init_process_group: "
                        "close rendezvous store after failure",
                        close_exc,
                    )


def _destroy_process_group(group=None):
    _context = get_install_context(jt).state["distributed_api"]
    state = _context['state']
    world_group = _context['world_group']
    if group is None:
        if not _is_world_registered(_context):
            raise AssertionError("Process group cannot be None")
    elif group is not world_group:
        if group == _NON_GROUP_MEMBER:
            return None
        if group not in _context['pg_map']:
            raise AssertionError("Process group cannot be None")
        _process_group.destroy_process_group(group)
        _context['pg_map'].pop(group, None)
        return None
    state.pop("nccl_barrier", None)
    state.pop("nccl_barrier_sequence", None)

    native_store = _process_group.get_default_store()
    has_live_multi_comm = (
        _native_distributed_active()
        and (_process_group._runtime_distributed() or _process_group.get_world_size() > 1)
    )
    active_backend = (_process_group.get_backend()
                      if has_live_multi_comm
                      else getattr(world_group, "_compat_destroyed_backend", None))
    if active_backend == "nccl" and _process_group.is_initialized():
        jt.compile_extern.cancel_pending_nccl()
    for pg in list(_context['pg_map']):
        if pg is not world_group:
            _process_group.destroy_process_group(pg)
    _process_group.destroy_process_group()
    store = state.get("store")
    if store is not native_store:
        close = getattr(store, "close", None)
        if callable(close):
            close()
    state["store"] = None
    state["initialized"] = False
    state["explicit_init"] = False
    world_group._compat_destroyed = False
    world_group._compat_destroyed_backend = (
        active_backend if active_backend in ("hccl", "nccl", "mpi") else None)
    _context['pg_map'].clear()
    dist_mod = _context.get("dist")
    if dist_mod is not None:
        if hasattr(dist_mod, "GroupMember"):
            dist_mod.GroupMember.WORLD = None
        if hasattr(dist_mod, "group"):
            dist_mod.group.WORLD = None
    return None


def _get_rank(group=None):
    if group == _NON_GROUP_MEMBER:
        return -1
    if group is None:
        _require_default_group()
        return _distributed_rank()
    _context = get_install_context(jt).state["distributed_api"]
    if group not in _context["pg_map"]:
        raise ValueError(f"Group {group} is not registered.")
    rank = getattr(group, "rank", None)
    return int(rank() if callable(rank) else rank or 0)


def _get_world_size(group=None):
    if group == _NON_GROUP_MEMBER:
        return -1
    if group is None:
        _require_default_group()
        return _distributed_world_size()
    _context = get_install_context(jt).state["distributed_api"]
    if group not in _context["pg_map"]:
        raise ValueError(f"Group {group} is not registered.")
    return _group_size(group)


def _current_graph_task_id():
    # torch's graph-task id is live while backward hooks run. The shim's
    # post-accumulate participation scope is that window (see gradient_task);
    # outside it the answer stays -1, torch's "ordinary forward" value.
    return _current_graph_task_id_state()


def _api_will_engine_execute_node(node):
    """``torch._C._will_engine_execute_node`` over the shim's accumulators.

    DeepSpeed's ``count_used_parameters_in_backward`` sums this over the
    objects ``torch.autograd.graph._get_grad_fn_or_grad_acc`` returns; for a
    leaf that object exposes ``variable`` and participation is known while the
    post-accumulate phase runs.
    """
    return _will_engine_execute_node_state(node)


class _ReduceOp:
    SUM = 0
    MEAN = 1
    AVG = 1
    MAX = 2
    MIN = 3
    PRODUCT = 4
    BAND = 5
    BOR = 6
    BXOR = 7
    PREMUL_SUM = 8


_ReduceOp.RedOpType = _ReduceOp

_IDENTITY_SINGLE_RANK_OPS = frozenset((
    _ReduceOp.SUM, _ReduceOp.MEAN, _ReduceOp.AVG,
    _ReduceOp.MAX, _ReduceOp.MIN, _ReduceOp.PRODUCT,
    _ReduceOp.BAND, _ReduceOp.BOR, _ReduceOp.BXOR,
))
_ORIG_PG_ALL_REDUCE = getattr(_JittorProcessGroup, "all_reduce", None)
_ORIG_PG_ALL_REDUCE_IMPL = getattr(_JittorProcessGroup, "_all_reduce", None)
_ORIG_PG_ALL_REDUCE_ASYNC = getattr(_JittorProcessGroup, "_all_reduce_async", None)


def _nccl_direct_target(group):
    if (_step_capture.active() or _step_capture.tracing()
            or getattr(_graph_replay._capture_state, "stack", ())):
        return None, 0
    nccl = getattr(jt.compile_extern, "nccl", None)
    if nccl is None:
        return None, 0
    if group is None:
        if not (_process_group.is_initialized() and _process_group.get_backend() == "nccl"):
            return None, 0
        return nccl, 0
    backend_fn = getattr(group, "_collective_backend", None)
    handle_fn = getattr(group, "_collective_handle", None)
    if not callable(backend_fn) or not callable(handle_fn):
        return None, 0
    if backend_fn() != "nccl":
        return None, 0
    handle = handle_fn()
    return (nccl, int(handle or 0)) if handle is not None else (None, 0)


def _all_reduce(tensor, op=_ReduceOp.SUM, group=None, async_op=False):

    _opaque_for_graph_replay("torch.distributed.all_reduce")
    size = _require_supported_group(group, allow_subgroup=True, allow_nonmember=True)
    if size == 0:
        # This rank is not in the group, so it issues nothing and must not
        # flush: syncing here would make a non-participant pay for -- and wait
        # on -- work it is not part of.
        return _collective_result(tensor, async_op, issued=False)
    reduce_name = _reduce_name(op, _ReduceOp)
    if not hasattr(tensor, "shape"):
        raise TypeError("Expected tensor to be a torch.Tensor")
    raw_dtype = getattr(tensor, "dtype", None)
    dtype_str = ""
    if raw_dtype is not None:
        from jittor._core.dtypes import dtype_name as _dtype_name
        dtype_str = _dtype_name(raw_dtype)
    _check_bitwise_dtype(reduce_name, dtype_str)
    if reduce_name == "mean" and dtype_str == "bool":
        raise TypeError("Cannot use ReduceOp.AVG with boolean inputs")
    if (size == 1
            and op in _IDENTITY_SINGLE_RANK_OPS
            and (group is None or (
                type(group) is _JittorProcessGroup
                and "_all_reduce" not in group.__dict__
                and "all_reduce" not in group.__dict__
                and "_all_reduce_async" not in group.__dict__
                and getattr(_JittorProcessGroup, "_all_reduce", None) is _ORIG_PG_ALL_REDUCE_IMPL
                and getattr(_JittorProcessGroup, "all_reduce", None) is _ORIG_PG_ALL_REDUCE
                and getattr(_JittorProcessGroup, "_all_reduce_async", None) is _ORIG_PG_ALL_REDUCE_ASYNC
            ))):
        return _collective_result(tensor, async_op, issued=False)
    if async_op and size > 1 and (comm := _gloo_comm(group)) is not None:
        return _async_gloo(comm, tensor, comm.all_reduce_array, tensor, reduce_name)
    if size > 1 and reduce_name == "mean" and dtype_str == "uint8":
        backend = None
        if group is not None and callable(getattr(group, "_collective_backend", None)):
            backend = group._collective_backend()
        elif _process_group.is_initialized():
            backend = _process_group.get_backend()
        if backend == "nccl":
            # PyTorch NCCL AVG on uint8 wraps modulo 256 in the SUM phase
            # before integer division by world_size; match that semantics.
            if group is not None and hasattr(group, "_all_reduce"):
                summed = group._all_reduce(tensor, "sum")
            else:
                summed = tensor.mpi_all_reduce("sum")
            _copy_tensor(tensor, (summed.cast("int32") // size).cast("uint8"))
            return _collective_result(tensor, async_op, issued=True)
    if (size > 1 and isinstance(tensor, jt.Var)
            and getattr(tensor, "_torch_wrapper_meta", None) is None
            and reduce_name in ("sum", "max", "min", "product")):
        nccl, handle = _nccl_direct_target(group)
        direct = getattr(nccl, "nccl_direct_all_reduce", None) if nccl is not None else None
        if callable(direct) and direct(tensor, handle, reduce_name, True):
            return _work(tensor) if async_op else None
    if group is not None and hasattr(group, "_all_reduce"):
        result = group._all_reduce(tensor, reduce_name)
        _copy_tensor(tensor, result)
        return _collective_result(tensor, async_op, issued=True)
    if size > 1 and _process_group.is_initialized() and _process_group.get_backend() == "gloo":
        result = _process_group.all_reduce(tensor, op=reduce_name)
        _copy_tensor(tensor, result)
        return _collective_result(tensor, async_op, issued=True)
    if size > 1:
        if reduce_name in ("sum", "mean"):
            result = tensor.mpi_all_reduce(reduce_name)
        elif reduce_name in ("max", "min", "product") and _process_group.is_initialized():
            result = _process_group.all_reduce(tensor, op=reduce_name)
        else:
            gathered = _native_all_gather_flat(tensor).reshape(
                (size,) + tuple(tensor.shape))
            result = gathered[0]
            for rank in range(1, size):
                if reduce_name == "max":
                    result = jt.maximum(result, gathered[rank])
                elif reduce_name == "min":
                    result = jt.minimum(result, gathered[rank])
                elif reduce_name == "band":
                    result = result & gathered[rank]
                elif reduce_name == "bor":
                    result = result | gathered[rank]
                elif reduce_name == "bxor":
                    result = result ^ gathered[rank]
                else:
                    result = result * gathered[rank]
        _copy_tensor(tensor, result)
    return _collective_result(tensor, async_op, issued=size > 1)


def _all_gather(tensor_list, tensor, group=None, async_op=False):

    _opaque_for_graph_replay("torch.distributed.all_gather")
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return _collective_result(tensor_list, async_op, issued=False)
    if len(tensor_list) < size:
        raise ValueError("all_gather output list is shorter than group size")
    if async_op and size > 1 and (comm := _gloo_comm(group)) is not None:
        return _async_gloo(comm, tensor_list, comm.all_gather_array, tensor.reshape((-1,)))
    # A materialized second slice at offset zero cannot follow a nonempty
    # first slice in the same allocation. Avoid Python metadata lookups and
    # native argument conversion for ordinary lists of independent buffers.
    if (size > 1 and isinstance(tensor_list[1], jt.Var)
            and (not tensor_list[1].is_finished or tensor_list[1]._storage_offset() != 0)
            and isinstance(tensor, jt.Var)
            and getattr(tensor, "_torch_wrapper_meta", None) is None):
        nccl, handle = _nccl_direct_target(group)
        direct = getattr(nccl, "nccl_direct_all_gather_packed", None)
        if callable(direct):
            dsts = list(tensor_list[:size])
            if (all(isinstance(dst, jt.Var) and getattr(dst, "_torch_wrapper_meta", None) is None
                    for dst in dsts) and direct(dsts, tensor, handle, True)):
                return _work(tensor_list) if async_op else None
    if size == 1:
        _copy_tensor(tensor_list[0], tensor)
    else:
        gathered = _native_all_gather_flat(tensor, group=group)
        numel = math.prod(int(dim) for dim in tensor.shape)
        for rank in range(size):
            part = gathered[rank * numel:(rank + 1) * numel].reshape(
                tensor.shape)
            _copy_tensor(tensor_list[rank], part)
    return _collective_result(tensor_list, async_op, issued=size > 1)


def _all_gather_into_tensor(output_tensor, input_tensor, group=None,
                            async_op=False):
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return _collective_result(output_tensor, async_op, issued=False)
    if async_op and size > 1 and (comm := _gloo_comm(group)) is not None:
        return _async_gloo(comm, output_tensor, comm.all_gather_array, input_tensor.reshape((-1,)))
    if (size > 1 and isinstance(output_tensor, jt.Var) and isinstance(input_tensor, jt.Var)
            and getattr(output_tensor, "_torch_wrapper_meta", None) is None
            and getattr(input_tensor, "_torch_wrapper_meta", None) is None):
        nccl, handle = _nccl_direct_target(group)
        direct = getattr(nccl, "nccl_direct_all_gather", None) if nccl is not None else None
        if callable(direct) and direct(output_tensor, input_tensor, handle, True):
            return _work(output_tensor) if async_op else None
    gathered = (
        input_tensor.reshape((-1,)) if size == 1
        else _native_all_gather_flat(input_tensor, group=group)
    )
    _copy_tensor(output_tensor, gathered.reshape(output_tensor.shape))
    return _collective_result(output_tensor, async_op, issued=size > 1)


def _reduce_scatter_tensor(output, input, op=_ReduceOp.SUM, group=None, async_op=False):
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return _collective_result(output, async_op, issued=False)
    operation = _reduce_name(op, _ReduceOp)
    from jittor._core.dtypes import dtype_name
    dtype = dtype_name(input.dtype)
    _check_bitwise_dtype(operation, dtype)
    if (operation == "mean" and _api_dist_get_backend(group) == "gloo"
            and dtype.startswith(("bool", "int", "uint"))):
        raise RuntimeError(f"result type Float can't be cast to the desired output type {dtype}")
    if int(input.numel()) != int(output.numel()) * size:
        raise ValueError("reduce_scatter input size must match the output and group")
    if async_op and size > 1 and (comm := _gloo_comm(group)) is not None:
        return _async_gloo(comm, output, comm.reduce_scatter_array,
                           input.reshape((-1,)), operation)
    if (size > 1 and operation == "sum" and isinstance(output, jt.Var) and isinstance(input, jt.Var)
            and getattr(output, "_torch_wrapper_meta", None) is None
            and getattr(input, "_torch_wrapper_meta", None) is None):
        nccl, handle = _nccl_direct_target(group)
        direct = getattr(nccl, "nccl_direct_reduce_scatter", None) if nccl is not None else None
        if callable(direct) and direct(output, input, handle, "sum", True):
            return _work(output) if async_op else None
    world = get_install_context(jt).state["distributed_api"]["world_group"]
    active_group = world if group is None else group
    flat = input.reshape((-1,))
    result = (flat if size == 1 else active_group.reduce_scatter(flat, operation))
    _copy_tensor(output, result.reshape(output.shape))
    return _collective_result(output, async_op, issued=size > 1)


def _reduce_scatter(output, input_list, op=_ReduceOp.SUM, group=None, async_op=False):

    _opaque_for_graph_replay("torch.distributed.reduce_scatter")
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return _collective_result(output, async_op, issued=False)
    if len(input_list) != size:
        raise ValueError("reduce_scatter needs one input tensor per group rank")
    if any(int(value.numel()) != int(output.numel()) for value in input_list):
        raise ValueError("reduce_scatter input tensors must match the output size")
    flattened = jt.concat([value.reshape((-1,)) for value in input_list], dim=0)
    return _reduce_scatter_tensor(output, flattened, op, group, async_op)


def _group_rank(group, global_rank, group_rank):
    """Resolve one rank spelling, leaving local root checks to the backend."""
    if group_rank is not None:
        if global_rank is not None:
            raise ValueError("Can't specify both group_rank and global_rank")
        return int(group_rank)
    if global_rank is None:
        raise ValueError("Must specify global_rank or group_rank")
    if getattr(group, "ranks", None) is None:
        return int(global_rank)
    return _api_dist_get_group_rank(group, global_rank)


def _world_rank(group, local):
    if getattr(group, "ranks", None) is None:
        return local
    return _api_dist_get_global_rank(group, local)


def _check_root(root, size, operation, group):
    if not 0 <= root < size:
        if _api_dist_get_backend(group) == "gloo":
            raise RuntimeError(f"ProcessGroupGloo::{operation}: invalid root rank: {root}")
        raise ValueError(f"{operation} root rank is outside the process group")


def _broadcast(tensor, src=None, group=None, async_op=False, group_src=None):

    _opaque_for_graph_replay("torch.distributed.broadcast")
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return _collective_result(tensor, async_op, issued=False)
    local_root = _group_rank(group, src, group_src)
    _check_root(local_root, size, "broadcast", group)
    root = _world_rank(group, local_root)
    if async_op and size > 1 and (comm := _gloo_comm(group)) is not None:
        return _async_gloo(comm, tensor, comm.broadcast_array, tensor, local_root)
    if (size > 1 and isinstance(tensor, jt.Var)
            and getattr(tensor, "_torch_wrapper_meta", None) is None):
        nccl, handle = _nccl_direct_target(group)
        direct = getattr(nccl, "nccl_direct_broadcast", None)
        if callable(direct) and direct(tensor, local_root, handle, True):
            return _work(tensor) if async_op else None
    if size > 1:
        use_pg = (
            group is not None
            or (_process_group.is_initialized() and _process_group.get_backend() == "gloo")
        )
        result = (_process_group.broadcast(tensor, src=root, group=group)
                  if use_pg else tensor.mpi_broadcast(root))
        _copy_tensor(tensor, result)
    return _collective_result(tensor, async_op, issued=size > 1)


def _wait_for_nccl_barrier_members(size):
    state = get_install_context(jt).state["distributed_api"]["state"]
    rendezvous = state.get("nccl_barrier")
    if rendezvous is None:
        return
    store, timeout = rendezvous
    sequence = state["nccl_barrier_sequence"]
    state["nccl_barrier_sequence"] = sequence + 1
    rank = _distributed_rank()
    store.set(f"{sequence}/{rank}", b"1")
    try:
        store.wait([f"{sequence}/{peer}" for peer in range(size)], timeout=timeout)
    except (TimeoutError, RuntimeError) as exc:
        raise RuntimeError(f"NCCL barrier {sequence} failed on rank {rank}: {exc}") from exc


def _barrier(group=None, async_op=False, device_ids=None):
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return _collective_result(None, async_op, issued=False)
    device_index = _resolve_barrier_device_index(device_ids)
    if size > 1 and _process_group.is_initialized() and _process_group.get_backend(group) == "gloo":
        if async_op:
            comm = _gloo_comm(group)
            return _work(pending=comm.submit_collective(comm.barrier))
        _process_group.barrier(group=group)
        return _collective_result(None, async_op, issued=False)
    marker = None
    if size > 1:
        if group is not None and hasattr(group, "barrier"):
            group.barrier()
            return _collective_result(None, async_op, issued=False)
        if group is None and not async_op and _api_dist_get_backend() == "nccl":
            _wait_for_nccl_barrier_members(size)
        with _process_group._nccl_comm_device_scope(device_index):
            marker = jt.array(np.asarray([_distributed_rank()], dtype=np.int32))
            marker = marker.mpi_all_reduce("sum")
            marker.sync(device_sync=not async_op)
    return _collective_result(marker, async_op, issued=False)


def _broadcast_object_list(object_list, src=None, group=None, device=None,
                           group_src=None):
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return None
    if src is None and group_src is None:
        src = 0
    source = _group_rank(group, src, group_src)
    _check_root(source, size, "broadcast", group)
    gathered = [None] * size
    local = object_list if _get_rank(group) == source else None
    _native_all_gather_object(gathered, local, group)
    object_list[:] = gathered[source]
    return None


def _gather_object(obj, object_gather_list=None, dst=None, group=None,
                   group_dst=None):
    size = _require_supported_group(group, allow_subgroup=True)
    if group is not None and _get_rank(group) < 0:
        return None
    if dst is None and group_dst is None:
        dst = 0
    destination = _group_rank(group, dst, group_dst)
    is_destination = _get_rank(group) == destination
    if is_destination:
        if object_gather_list is None:
            raise ValueError(
                "gather_object requires an output list on the destination rank")
        if len(object_gather_list) < size:
            raise ValueError(
                "gather_object output list is shorter than group size")
    elif object_gather_list is not None:
        raise ValueError(
            "gather_object output list must be None on non-destination ranks")

    _check_root(destination, size, "gather", group)
    gathered = [None] * size
    _native_all_gather_object(gathered, obj, group)
    if is_destination:
        object_gather_list[:size] = gathered
    return None


_GLOO_SUBGROUP_SEQ = 0


def _new_group(ranks=None, *args, **kwargs):
    global _GLOO_SUBGROUP_SEQ
    return_nonmember = bool(kwargs.pop("_return_nonmember_token", True))
    _require_supported_group(None, allow_subgroup=True)
    _context = get_install_context(jt).state["distributed_api"]
    pg_map = _context["pg_map"]
    req_backend = kwargs.get("backend", args[1] if len(args) > 1 else None)
    if req_backend is not None:
        validated_sub_backend = _validate_torch_backend(req_backend)
    else:
        validated_sub_backend = None
    req_backend_str = (
        validated_sub_backend
        if validated_sub_backend is not None
        else _api_dist_get_backend()
    )
    world_sz = _distributed_world_size()
    my_rank = _distributed_rank()
    normalized = (
        tuple(range(world_sz))
        if ranks is None else tuple(int(rank) for rank in ranks)
    )
    if not normalized:
        raise ValueError("process group ranks cannot be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError("process group ranks must be unique")
    if any(rank < 0 or rank >= world_sz for rank in normalized):
        raise ValueError("process group rank is outside WORLD")

    store = _context["state"].get("store")
    if req_backend_str == "gloo" and store is not None and len(normalized) > 1:
        _GLOO_SUBGROUP_SEQ += 1
        seq = _GLOO_SUBGROUP_SEQ
        if my_rank not in normalized and return_nonmember:
            return _NON_GROUP_MEMBER
        from jittor.distributed.gloo import GlooCommunicator
        group = _JittorProcessGroup(normalized, "subgroup")
        group._backend_kind = "gloo"
        group._backend_handle = seq
        local_rank = group.rank()
        if local_rank >= 0:
            timeout = float(os.environ.get("JT_RENDEZVOUS_TIMEOUT_S", "300"))
            group._gloo_comm = GlooCommunicator(
                store,
                rank=local_rank,
                world_size=len(normalized),
                prefix="jittor/torch/gloo/subgroup/{}".format(seq),
                timeout=timeout,
            )
        _process_group._STATE["pg_map"][group] = ("gloo",)
        pg_map[group] = ("gloo",)
        return group

    if my_rank not in normalized and return_nonmember:
        return _NON_GROUP_MEMBER
    group = _process_group.new_group(ranks)
    if validated_sub_backend is not None and hasattr(group, "_backend_kind"):
        group._backend_kind = validated_sub_backend
    pg_map[group] = (group._get_backend_name(),)
    return group


class Backend(str):
    GLOO = "gloo"
    NCCL = "nccl"
    MPI = "mpi"
    UCC = "ucc"
    UNDEFINED = "undefined"
    default_device_backend_map = {"cpu": "gloo", "cuda": "nccl"}


class HashStore(Store):
    """Thread-safe in-memory key-value store matching ``torch.distributed.HashStore``."""


class P2POp:
    def __init__(self, op, tensor, peer=None, group=None, tag=0, group_peer=None):
        if op is not _isend and op is not _irecv:
            raise ValueError(
                "Invalid ``op``. Expected ``op`` to be of type "
                "``torch.distributed.isend`` or ``torch.distributed.irecv``.")
        if not isinstance(tensor, jt.Var):
            raise TypeError("Invalid function argument. Expected parameter `tensor` of type torch.Tensor")
        self.op = op
        self.tensor = tensor
        self.group = _require_default_group() if group is None else group
        self.group_peer = _group_rank(self.group, peer, group_peer)
        self.peer = _world_rank(self.group, self.group_peer)
        self.tag = int(tag)


def _send(tensor, dst=None, group=None, tag=0, group_dst=None):
    _isend(tensor, dst, group, tag, group_dst).wait()


def _recv(tensor, src=None, group=None, tag=0, group_src=None):
    work = _irecv(tensor, src, group, tag, group_src)
    if work is None:
        return -1
    return _world_rank(group, work.source_rank())


def _isend(tensor, dst=None, group=None, tag=0, group_dst=None):
    entry = P2POp(_isend, tensor, dst, group, tag, group_dst)
    if _get_rank(entry.group) < 0:
        raise ValueError("calling rank is not a member of this process group")
    comm = _gloo_comm(entry.group)
    if comm is not None:
        peer = entry.group._p2p_peer(entry.peer)
        pending = comm.isend_array(tensor.detach().numpy(), peer, entry.tag)
        return _work(pending=pending)
    return _work(native=entry.group.isend(tensor, entry.peer, entry.tag))


def _irecv(tensor, src=None, group=None, tag=0, group_src=None):
    active = _require_default_group() if group is None else group
    if _get_rank(active) < 0:
        return None
    if not isinstance(tensor, jt.Var):
        raise TypeError("Expected tensor to be a torch.Tensor")
    peer = local = None
    if src is not None or group_src is not None:
        local = _group_rank(active, src, group_src)
        peer = _world_rank(active, local)
        active._p2p_peer(peer)
    comm = _gloo_comm(active)
    if comm is not None:
        jt.sync_all()
        pending = comm.irecv_array(tensor.detach().numpy(), local, int(tag))
        return _work(pending=pending)
    if peer is None:
        raise RuntimeError("any-source receive requires a multi-rank Gloo group")
    return _work(native=active.irecv(tensor, peer, tag), source=local)


def _batch_isend_irecv(p2p_op_list):
    if not isinstance(p2p_op_list, list) or not all(
            isinstance(op, P2POp) for op in p2p_op_list):
        raise ValueError(
            "Invalid ``p2p_op_list``. Each op is expected to be of type "
            "``torch.distributed.P2POp``.")
    group = p2p_op_list[0].group
    if any(op.group is not group for op in p2p_op_list):
        raise ValueError("All ops need to use the same group.")
    if _gloo_comm(group) is not None:
        return [op.op(op.tensor, op.peer, group, op.tag) for op in p2p_op_list]
    entries = [(op.op is _isend, op.tensor, op.peer, op.tag) for op in p2p_op_list]
    return [_work(native=handle, source=op.group_peer if op.op is _irecv else None)
            for handle, op in zip(group.batch_isend_irecv(entries), p2p_op_list)]


def _new_subgroups_by_enumeration(ranks_per_subgroup_list=None, *args, **kwargs):
    _require_supported_group(None, allow_subgroup=True)
    world = _distributed_world_size()
    groups = []
    seen = set()
    # Validate the entire partition before any rank enters a collective.
    # Even a single list of length WORLD can contain bad or repeated ranks.
    for ranks in ranks_per_subgroup_list or ():
        members = _process_group._normalize_group_ranks(ranks, world)
        overlap = seen.intersection(members)
        if overlap:
            raise ValueError(f"Rank {min(overlap)} has appeared in multiple subgroups")
        seen.update(members)
        groups.append(members)
    if not groups:
        raise ValueError("ranks_per_subgroup_list cannot be empty")
    dist = get_install_context(jt).state["distributed_api"]["dist"]
    if len(groups) == 1 and groups[0] == tuple(range(world)):
        return dist.group.WORLD, [dist.group.WORLD]

    rank = _distributed_rank()
    current = None
    process_groups = []
    try:
        with ExitStack() as rollback:
            for members in groups:
                group = _new_group(members, *args, _return_nonmember_token=False, **kwargs)
                rollback.callback(_destroy_process_group, group)
                process_groups.append(group)
                if rank in members:
                    current = group
            rollback.pop_all()
    except NotImplementedError:
        from ...stub_policy import unimplemented
        return unimplemented(
            "torch.distributed.new_subgroups_by_enumeration",
            "hand back the WORLD group for every requested subgroup, so "
            "a subgroup collective silently reduces across all %d ranks"
            % world,
            "This runtime has no available subgroup backend.",
            stub_result=(dist.group.WORLD, [dist.group.WORLD]))
    return current, process_groups


class JoinHook:
    def main_hook(self):
        return None
    def post_hook(self, is_last_joiner):
        return None


class Joinable:
    def __init__(self, *a, **k):
        pass
    @property
    def join_hook(self):
        return JoinHook()
    @property
    def join_device(self):
        return None
    @property
    def join_process_group(self):
        _context = get_install_context(jt).state["distributed_api"]
        dist = _context['dist']
        return dist.group.WORLD


class Join:
    def __init__(self, joinables, enable=True, throw_on_early_termination=False, **kwargs):
        self.joinables = list(joinables) if joinables is not None else []
        self.enable = enable
        self.throw_on_early_termination = throw_on_early_termination
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        return False
    @staticmethod
    def notify_join_context(joinable):
        return None
    @staticmethod
    def notify_join_context_enabled(joinable):
        return False


class _DeviceMesh:
    def __init__(self, device_type=None, mesh=None, *, mesh_dim_names=None, **k):
        self.device_type = device_type
        self.mesh = mesh
        self.mesh_dim_names = mesh_dim_names
    def __getitem__(self, *a, **k): return self
    def size(self, *a, **k): return 1
    def get_rank(self, *a, **k): return 0
    def get_group(self, *a, **k): return None
    def get_local_rank(self, *a, **k): return 0


def _init_device_mesh(device_type=None, mesh_shape=None, *, mesh_dim_names=None, **k):
    return _DeviceMesh(device_type=device_type, mesh=mesh_shape,
                       mesh_dim_names=mesh_dim_names)


def _autograd_all_reduce(input, op=_ReduceOp.SUM, group=None, *a, **k):
    """Differentiable all-reduce -- real on >1 rank, identity on 1 rank.

    Was `lambda input, *a, **k: input`: on N ranks both the value AND the
    gradient were wrong, with no error. On a single rank an all-reduce IS
    the identity, so that case stays exact.
    """
    size = _require_supported_group(
        group, allow_subgroup=True, allow_nonmember=True)
    if size == 0:
        return input
    reduce_name = _reduce_name(op, _ReduceOp)
    if group is not None and hasattr(group, "_all_reduce"):
        return group._all_reduce(input, reduce_name)
    if size <= 1:
        return input
    if reduce_name in ("sum", "mean"):
        # nccl_all_reduce is a real jittor op, so this stays differentiable.
        return input.mpi_all_reduce(reduce_name)
    from ...stub_policy import unimplemented
    return unimplemented(
        "torch.distributed.nn.all_reduce(op=%s)" % reduce_name,
        "return the local tensor unchanged, so both the value and its "
        "gradient are wrong on every rank",
        "Only sum and mean are differentiable here.",
        stub_result=input)


def _symmetric_memory_unavailable(*args, **kwargs):
    raise RuntimeError("Jittor symmetric memory is unavailable")


class _DeferredFutureError:
    """An explicit set_exception is unwrapped on wait, including after collect_all."""

    def __init__(self, error):
        self.error = error


class Future:
    def __init__(self, devices=None):
        self._future = concurrent.futures.Future()

    @classmethod
    def __class_getitem__(cls, item):
        import types as _types
        return _types.GenericAlias(cls, item)

    def done(self):
        return self._future.done()

    def set_result(self, value):
        self._future.set_result(value)

    def set_exception(self, exception):
        if not isinstance(exception, Exception):
            raise AssertionError("Future.set_exception expects an Exception")
        self._future.set_result(_DeferredFutureError(exception))

    def value(self):
        if not self.done():
            raise RuntimeError("Future doesn't have a value")
        return self.wait()

    def wait(self):
        value = self._future.result()
        if isinstance(value, _DeferredFutureError):
            raise value.error
        return value

    def add_done_callback(self, callback):
        self._future.add_done_callback(lambda _: callback(self))

    def then(self, callback):
        result_future = Future()

        def complete(source):
            try:
                value = callback(source)
            except Exception as error:
                # A failing callback completes the underlying future exceptionally.
                result_future._future.set_exception(error)
            else:
                result_future.set_result(value)

        self.add_done_callback(complete)
        return result_future


def _futures_collect_all(futures):
    """Wait for all inputs unless a callback fails, preserving input order."""
    items = list(futures)
    result = Future()
    remaining = len(items)
    settled = False
    lock = threading.Lock()

    def completed(child):
        nonlocal remaining, settled
        error = child._future.exception()
        to_fail = None
        to_succeed = False
        with lock:
            if not settled:
                if error is not None:
                    settled = True
                    to_fail = error
                else:
                    remaining -= 1
                    if remaining == 0:
                        settled = True
                        to_succeed = True
        if to_fail is not None:
            result._future.set_exception(to_fail)
        elif to_succeed:
            # All inputs are now ready. Propagate the first explicit exception
            # in input order, preserving deferred errors through nested groups.
            for item in items:
                value = item._future.result()
                if isinstance(value, _DeferredFutureError):
                    result.set_result(value)
                    return
            result.set_result(items)

    if items:
        for item in items:
            item.add_done_callback(completed)
    else:
        result.set_result(items)
    return result


def _futures_wait_all(futures):
    """Wait on all ``Future``s in order and return their values."""
    return [fut.wait() for fut in futures]


class ZeroRedundancyOptimizer:
    """``torch.distributed.optim.ZeroRedundancyOptimizer`` wrapper over a base optimizer."""

    def __init__(
        self,
        params,
        optimizer_class,
        process_group=None,
        parameters_as_bucket_view=False,
        overlap_with_ddp=False,
        **defaults,
    ):
        self.process_group = process_group
        self.parameters_as_bucket_view = bool(parameters_as_bucket_view)
        self.overlap_with_ddp = bool(overlap_with_ddp)
        self._optimizer_class = optimizer_class
        self._defaults = dict(defaults)
        self.optim = optimizer_class(params, **defaults)
        self.param_groups = self.optim.param_groups
        self.defaults = getattr(self.optim, "defaults", self._defaults)

    @property
    def state(self):
        return getattr(self.optim, "state", {})

    def zero_grad(self, set_to_none=True):
        return self.optim.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None, **kwargs):
        result = self.optim.step(closure=closure, **kwargs) if closure is not None else self.optim.step(**kwargs)
        if _group_size(self.process_group) > 1:
            for group in self.param_groups:
                for p in group.get("params", ()):
                    if isinstance(p, jt.Var):
                        _broadcast(p, src=0, group=self.process_group)
        return result

    def add_param_group(self, param_group):
        self.optim.add_param_group(param_group)
        self.param_groups = self.optim.param_groups

    def consolidate_state_dict(self, to=0):
        self._consolidated_state = self.optim.state_dict()

    def state_dict(self):
        return self.optim.state_dict()

    def load_state_dict(self, state_dict):
        return self.optim.load_state_dict(state_dict)


FileSystemReader = _checkpoint_meta.FileSystemReader
FileSystemWriter = _checkpoint_meta.FileSystemWriter


@dataclass
class StateDictOptions:
    """Public checkpoint options support standard dataclass transformations."""
    full_state_dict: bool = False
    cpu_offload: bool = False
    ignore_frozen_params: bool = False
    keep_submodule_prefixes: bool = True
    strict: bool = True
    broadcast_from_rank0: bool = False
    flatten_optimizer_state_dict: bool = False
    dsd_fqn_modifiers: str = "_fqn_modifiers"


def _get_model_state_dict(model, submodules=None, *, options=None):
    return get_model_state_dict(model, submodules=submodules, options=options)


def _set_model_state_dict(model, state_dict, *a, options=None, **k):
    if a or k:
        raise NotImplementedError("checkpoint model submodule selection is not supported")
    return set_model_state_dict(model, state_dict, options=options)


class GradBucket:
    """Importable DDP bucket type; native bucket communication is not exposed."""

    def __init__(self, *args, **kwargs):
        _stub_unimplemented("torch.distributed.GradBucket",
                            "invent a gradient bucket with no native storage or reduction")


class ShardedTensor:
    pass


class _RendezvousModule(_types.ModuleType):
    def __call__(self, *args, **kwargs):
        return self.rendezvous(*args, **kwargs)


def _extract_rdv_int(explicit, query_vals, env_name):
    if explicit is not None and int(explicit) >= 0:
        return int(explicit)
    if query_vals:
        return int(query_vals[0])
    if env_name is not None and env_name in os.environ:
        return int(os.environ[env_name])
    return None


def _rendezvous(url, rank=-1, world_size=-1, **kwargs):
    from urllib.parse import parse_qs, urlparse
    parsed = urlparse(str(url))
    scheme = parsed.scheme
    if scheme not in ("env", "tcp", "file"):
        label = f"{scheme}://" if scheme else str(url)
        raise RuntimeError(f"No rendezvous handler for {label}")
    query = parse_qs(parsed.query)
    if scheme == "env":
        resolved_rank = _extract_rdv_int(rank, query.get("rank"), "RANK")
        if resolved_rank is None:
            raise ValueError(
                "Error initializing torch.distributed using env:// rendezvous: "
                "environment variable RANK expected, but not set"
            )
        resolved_world = _extract_rdv_int(world_size, query.get("world_size"), "WORLD_SIZE")
        if resolved_world is None:
            raise ValueError(
                "Error initializing torch.distributed using env:// rendezvous: "
                "environment variable WORLD_SIZE expected, but not set"
            )
        if "MASTER_ADDR" not in os.environ or not os.environ["MASTER_ADDR"]:
            raise ValueError(
                "Error initializing torch.distributed using env:// rendezvous: "
                "environment variable MASTER_ADDR expected, but not set"
            )
        if "MASTER_PORT" not in os.environ or not os.environ["MASTER_PORT"]:
            raise ValueError(
                "Error initializing torch.distributed using env:// rendezvous: "
                "environment variable MASTER_PORT expected, but not set"
            )
    elif scheme == "file":
        if query.get("rank") and rank is not None and int(rank) >= 0:
            raise AssertionError("rank specified both in URL and as argument")
        if query.get("world_size") and world_size is not None and int(world_size) >= 0:
            raise AssertionError("world_size specified both in URL and as argument")
        resolved_rank = _extract_rdv_int(rank, query.get("rank"), None)
        if resolved_rank is None:
            raise ValueError(
                "Error initializing torch.distributed using file:// rendezvous: "
                "rank parameter missing"
            )
        resolved_world = _extract_rdv_int(world_size, query.get("world_size"), None)
        if resolved_world is None:
            raise ValueError(
                "Error initializing torch.distributed using file:// rendezvous: "
                "world_size parameter missing"
            )
    else:
        if query.get("rank") and rank is not None and int(rank) >= 0:
            raise AssertionError("rank specified both in URL and as argument")
        if query.get("world_size") and world_size is not None and int(world_size) >= 0:
            raise AssertionError("world_size specified both in URL and as argument")
        resolved_rank = _extract_rdv_int(rank, query.get("rank"), None)
        if resolved_rank is None:
            raise ValueError(
                "Error initializing torch.distributed using tcp:// rendezvous: "
                "rank parameter missing"
            )
        resolved_world = _extract_rdv_int(world_size, query.get("world_size"), None)
        if resolved_world is None:
            raise ValueError(
                "Error initializing torch.distributed using tcp:// rendezvous: "
                "world_size parameter missing"
            )
    yield from _store_rendezvous(
        url, rank=resolved_rank, world_size=resolved_world,
        timeout=kwargs.get("timeout"),
    )


class _Accel:
    type = "cuda" if getattr(jt.compiler, "has_cuda", 0) else "cpu"


class _DispatchKeyValue:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return "DispatchKey.%s" % self.name

    def __hash__(self):
        return hash(("DispatchKey", self.name))

    def __eq__(self, other):
        return isinstance(other, _DispatchKeyValue) and other.name == self.name


class _DispatchKey:
    pass


for _dk_name in ("CPU", "CUDA", "XPU", "HIP", "MPS", "Meta", "Autograd",
                 "AutogradCPU", "AutogradCUDA", "AutogradXPU", "AutogradOther",
                 "AutocastCPU", "AutocastCUDA", "AutocastXPU", "Autocast",
                 "CompositeExplicitAutograd", "CompositeImplicitAutograd",
                 "BackendSelect", "Python", "FuncTorchBatched", "SparseCPU",
                 "SparseCUDA", "NestedTensorCPU", "NestedTensorCUDA"):
    setattr(_DispatchKey, _dk_name, _DispatchKeyValue(_dk_name))


class _DispatchKeySet:
    """A set of dispatch keys.

    torchvision builds the autocast key set at import time and guards a
    registration with it; the compat layer dispatches eagerly, so the set only
    has to support construction, union, iteration and membership.
    """

    def __init__(self, *keys):
        flat = []
        for key in keys:
            if isinstance(key, _DispatchKeySet):
                flat.extend(key._keys)
            elif key is not None:
                flat.append(key)
        object.__setattr__(self, "_keys", tuple(flat))

    def __or__(self, other):
        return _DispatchKeySet(*(self._keys + tuple(other._keys)))

    def __ror__(self, other):
        return _DispatchKeySet(*(tuple(other._keys) + self._keys))

    def __iter__(self):
        return iter(self._keys)

    def __contains__(self, key):
        return key in self._keys

    def __len__(self):
        return len(self._keys)

    def __bool__(self):
        return bool(self._keys)

    def __hash__(self):
        return hash(self._keys)

    def __repr__(self):
        return "DispatchKeySet(%s)" % ", ".join(repr(k) for k in self._keys)


class _ExcludeDispatchKeyGuard:
    """Context manager that would exclude keys from dispatch.

    Dispatch here is eager and per-operator; nothing consults a key set, so
    the guard is a no-op scope.
    """

    def __init__(self, keys=None):
        self.keys = keys

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _CNS:
    @staticmethod
    def _get_accelerator():
        return _Accel()

    DispatchKey = _DispatchKey
    DispatchKeySet = _DispatchKeySet
    _ExcludeDispatchKeyGuard = _ExcludeDispatchKeyGuard


def _api_dist_is_available(*a, **k):
    return True


def _api_dist_is_backend_available(backend):
    name = str(backend).lower()
    if name == 'gloo':
        return True
    if name == 'nccl':
        return bool(getattr(jt, 'has_cuda', False))
    if name == 'mpi':
        return bool(getattr(jt.compile_extern, 'has_mpi', False))
    return False


def _api_dist_is_nccl_available():
    _context = get_install_context(jt).state["distributed_api"]
    dist = _context['dist']
    return dist.is_backend_available('nccl')


def _api_dist_is_gloo_available():
    _context = get_install_context(jt).state["distributed_api"]
    dist = _context['dist']
    return dist.is_backend_available('gloo')


def _api_dist_is_mpi_available():
    _context = get_install_context(jt).state["distributed_api"]
    dist = _context['dist']
    return dist.is_backend_available('mpi')


def _api_dist_is_ucc_available():
    return False


from ..context import InstallContext as _InstallContext
_DIST_CONTEXT_ATTR = _InstallContext.CONTEXT_ATTR
_DIST_STATE_CACHE = (None, None, None)


def _clear_dist_state_cache():
    global _DIST_STATE_CACHE
    _DIST_STATE_CACHE = (None, None, None)


def _api_dist_is_initialized(*a, **k):
    global _DIST_STATE_CACHE
    target, ctx, state = _DIST_STATE_CACHE
    if target is None or target.__dict__.get(_DIST_CONTEXT_ATTR) is not ctx:
        ctx = get_install_context(jt)
        state = ctx.state["distributed_api"]["state"]
        target = ctx.target_namespace
        if target.__dict__.get(_DIST_CONTEXT_ATTR) is ctx:
            _DIST_STATE_CACHE = (target, ctx, state)
    return bool(state['initialized'] or _native_distributed_active())


def _api_dist_get_backend(group=None):
    _context = get_install_context(jt).state["distributed_api"]
    if group is None:
        world_group = _require_default_group(_context)
        entry = _context["pg_map"].get(world_group)
        return entry[0] if entry else world_group._get_backend_name()
    if group == _NON_GROUP_MEMBER or group not in _context["pg_map"]:
        raise ValueError(f"Invalid process group specified: {group}")
    entry = _context["pg_map"].get(group)
    if entry:
        return entry[0]
    return group._get_backend_name() if hasattr(group, "_get_backend_name") else "undefined"


def _api_dist_get_global_rank(group, group_rank):
    _context = get_install_context(jt).state["distributed_api"]
    if group is None or group == _NON_GROUP_MEMBER or group not in _context["pg_map"]:
        raise ValueError(
            f"Group {group} is not registered, please create group with torch.distributed.new_group API"
        )
    ranks = _api_dist_get_process_group_ranks(group)
    idx = int(group_rank)
    if not (0 <= idx < len(ranks)):
        raise ValueError(f"Group rank {group_rank} is not part of group {group}")
    return int(ranks[idx])


def _api_dist_get_group_rank(group, global_rank):
    _context = get_install_context(jt).state["distributed_api"]
    if group is None or group == _NON_GROUP_MEMBER or group not in _context["pg_map"]:
        raise ValueError(
            f"Group {group} is not registered, please create group with torch.distributed.new_group API"
        )
    ranks = _api_dist_get_process_group_ranks(group)
    try:
        return int(ranks.index(int(global_rank)))
    except ValueError as exc:
        raise ValueError(f"Global rank {global_rank} is not part of group {group}") from exc


def _api_get_node_local_rank(fallback_rank: int | None = None) -> int:
    if "LOCAL_RANK" in os.environ:
        return int(os.environ["LOCAL_RANK"])
    if fallback_rank is not None:
        return int(fallback_rank)
    raise RuntimeError(
        "LOCAL_RANK is not in the environment. Consider passing fallback_rank to "
        "allow `get_node_local_rank` to work, assuming you are not running in a "
        "multi-device context and want the code to run locally instead."
    )


def _api_dist_get_process_group_ranks(group=None):
    _context = get_install_context(jt).state["distributed_api"]
    if group is None:
        _require_default_group(_context)
        return list(range(_distributed_world_size()))
    if group == _NON_GROUP_MEMBER or group not in _context["pg_map"]:
        raise ValueError(
            f"Group {group} is not registered, please create group with torch.distributed.new_group API"
        )
    return (
        list(range(_distributed_world_size()))
        if getattr(group, "ranks", None) is None
        else list(group.ranks)
    )


def _api_dist_is_torchelastic_launched(*a, **k):
    return False


def _api_c10d_is_xccl_available(*a, **k):
    return False


def _api_c10d_get_default_group(*a, **k):
    return _require_default_group()


def _api_c10d_get_default_store(*a, **k):
    _context = get_install_context(jt).state["distributed_api"]
    state = _context['state']
    return state['store']


def _api_c10d_get_default_timeout(*a, **k):
    return _datetime_c10d.timedelta(minutes=10)


def _api_c10d_unregister_process_group(*a, **k):
    return None


def _api_c10d_register_process_group(*a, **k):
    return None


def _api_c10d_resolve_process_group(name='world', *a, **k):
    _context = get_install_context(jt).state["distributed_api"]
    world_group = _context['world_group']
    return world_group


def _api_rpc_is_available(*a, **k):
    return False


def _api_rpc_init_rpc(*a, **k):
    return None


def _api_rpc_shutdown(*a, **k):
    return None


def _api_rpc_is_initialized():
    return False


def _api_rpc_require_initialized(func):
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        if not _api_rpc_is_initialized():
            raise RuntimeError(
                "RPC has not been initialized. Call torch.distributed.rpc.init_rpc first."
            )
        return func(*args, **kwargs)

    return wrapper


def _api_symmetric_memory_is_symm_mem_enabled_for_group(*a, **k):
    return False


def _api_checkpoint_sd_get_state_dict(model, optimizers=None, *a, **k):
    return get_state_dict(model, optimizers, *a, **k)


def _api_checkpoint_sd_set_state_dict(model, optimizers=None, model_state_dict=None, optim_state_dict=None, *a, **k):
    return set_state_dict(model, optimizers, *a, model_state_dict=model_state_dict or {},
                          optim_state_dict=optim_state_dict or {}, **k)


def _api_sharded_tensor_init_from_local_shards(shards, *a, **k):
    return shards[0] if shards else None


def _api_sharded_tensor_empty(*a, **k):
    return jt.empty(*a, **{kk: vv for kk, vv in k.items() if kk == 'dtype'})


from ...stub_policy import unimplemented as _stub_unimplemented, record_unimplemented as _record_unimplemented

class SerializationFormat:
    TORCH_SAVE = "torch_save"
    SAFETENSORS = "safetensors"

_dcp_save_effect = ("write no bytes at all while reporting a successful "
                    "save, silently discarding the checkpoint")


_dcp_hint = ("The default filesystem plan lives in jittor.compat.torch."
             "checkpoint_io; the low-level filesystem writer and planner "
             "entry points remain unsupported.")


DefaultSavePlanner = _checkpoint_meta.DefaultSavePlanner
DefaultLoadPlanner = _checkpoint_meta.DefaultLoadPlanner


def _api_checkpoint_fs_write_item(*args, **kwargs):
    return _stub_unimplemented('torch.distributed.checkpoint.filesystem._write_item', _dcp_save_effect, _dcp_hint, stub_result=None)


_api_checkpoint_fs_write_item._jittor_unimplemented = 'torch.distributed.checkpoint.filesystem._write_item'

def _install_distributed(g, registry=None):
    """Install Torch distributed compatibility over Jittor collectives.

    Transformers 5 imports torch.distributed at module import time for tensor
    parallel helpers even when no distributed execution is requested. The jittor
    torch shim keeps identity semantics by default. When Jittor was started by
    its distributed launcher, WORLD maps to the active NCCL/MPI communicator.
    """
    _modules = registry_for(g, registry).module_map
    import types as _types

    dist = _modules.get("torch.distributed")
    if dist is None:
        dist = _types.ModuleType("torch.distributed")
        _modules["torch.distributed"] = dist
    # Executable leaves need a filesystem spec for ``python -m``; publishing
    # a synthetic module in the registry alone cannot provide that entry point.
    dist.__path__ = [os.path.join(os.path.dirname(__file__), "..", "distributed_cli")]
    init_active = _native_distributed_active()
    # Keep state["initialized"] aligned with launcher-owned runtime activation
    # while tracking explicit init_process_group() calls separately so user code
    # under jtrun/MPI/HCCL can adopt WORLD once and a second call raises ValueError.
    state = {"initialized": init_active, "explicit_init": False, "store": None}
    world_group = _process_group.get_default_group()
    pg_map = {world_group: (world_group._get_backend_name(),)} if init_active else {}
    get_install_context(g).state["distributed_api"] = MappingProxyType({
        "state": state, "world_group": world_group, "pg_map": pg_map, "dist": dist,
    })

    dist.is_available = _api_dist_is_available
    dist.is_backend_available = _api_dist_is_backend_available
    dist.is_nccl_available = _api_dist_is_nccl_available
    dist.is_gloo_available = _api_dist_is_gloo_available
    dist.is_mpi_available = _api_dist_is_mpi_available
    dist.is_ucc_available = _api_dist_is_ucc_available
    dist.is_initialized = _api_dist_is_initialized
    dist.get_rank = _get_rank
    dist.get_world_size = _get_world_size
    dist.init_process_group = _init_process_group
    dist.destroy_process_group = _destroy_process_group
    dist.Backend = Backend
    dist.P2POp = P2POp
    dist.isend = _isend
    dist.irecv = _irecv
    dist.send = _send
    dist.recv = _recv
    dist.batch_isend_irecv = _batch_isend_irecv
    dist.get_backend = _api_dist_get_backend
    dist.barrier = _barrier
    dist.all_reduce = _all_reduce
    dist.all_gather = _all_gather
    dist.all_gather_into_tensor = _all_gather_into_tensor
    dist.reduce_scatter = _reduce_scatter
    dist.reduce_scatter_tensor = _reduce_scatter_tensor
    dist.broadcast = _broadcast
    dist.all_gather_object = _native_all_gather_object
    dist.broadcast_object_list = _broadcast_object_list
    dist.gather_object = _gather_object
    dist.new_group = _new_group

    dist.new_subgroups_by_enumeration = _new_subgroups_by_enumeration
    dist.get_global_rank = _api_dist_get_global_rank
    dist.get_group_rank = _api_dist_get_group_rank
    dist.get_process_group_ranks = _api_dist_get_process_group_ranks
    dist.get_node_local_rank = _api_get_node_local_rank
    dist.is_torchelastic_launched = _api_dist_is_torchelastic_launched
    dist.ReduceOp = getattr(dist, "ReduceOp", _ReduceOp)
    if not hasattr(dist.ReduceOp, "RedOpType"):
        dist.ReduceOp.RedOpType = dist.ReduceOp
    initial_world = world_group if init_active else None
    dist.GroupMember = type(
        "GroupMember", (), {"WORLD": initial_world, "NON_GROUP_MEMBER": _NON_GROUP_MEMBER})
    dist.group = type("group", (), {"WORLD": initial_world})

    for sub in ("tensor", "fsdp", "device_mesh", "algorithms", "_composable",
                "checkpoint", "_shard", "nn"):
        name = "torch.distributed." + sub
        mod = _modules.get(name)
        if mod is None:
            mod = _types.ModuleType(name)
            _modules[name] = mod
        setattr(dist, sub, mod)

    dist.algorithms.__path__ = getattr(dist.algorithms, "__path__", [])
    install_ddp_comm_hooks(_modules, dist.algorithms)
    install_model_averaging(_modules, dist.algorithms)
    const_mod = _modules.get("torch.distributed.constants")
    if const_mod is None:
        const_mod = _types.ModuleType("torch.distributed.constants")
        _modules["torch.distributed.constants"] = const_mod
    try:
        import datetime as _datetime_dist
        const_mod.default_pg_timeout = getattr(
            const_mod, "default_pg_timeout", _datetime_dist.timedelta(minutes=30)
        )
    except EXPECTED as exc:
        swallowed("torch/installers/distributed.py _install_distributed: import datetime as _datetime_dist", exc)
        const_mod.default_pg_timeout = getattr(const_mod, "default_pg_timeout", None)
    dist.constants = const_mod
    join_mod = _modules.get("torch.distributed.algorithms.join")
    if join_mod is None:
        join_mod = _types.ModuleType("torch.distributed.algorithms.join")
        _modules["torch.distributed.algorithms.join"] = join_mod
    join_mod.Join = Join
    join_mod.Joinable = Joinable
    join_mod.JoinHook = JoinHook
    dist.algorithms.join = join_mod

    dist.device_mesh.DeviceMesh = getattr(dist.device_mesh, "DeviceMesh", _DeviceMesh)
    dist.device_mesh.init_device_mesh = getattr(dist.device_mesh, "init_device_mesh", _init_device_mesh)
    dist.DeviceMesh = getattr(dist, "DeviceMesh", _DeviceMesh)
    dist.init_device_mesh = getattr(dist, "init_device_mesh", _init_device_mesh)
    dist.ProcessGroup = _JittorProcessGroup
    dist.GradBucket = GradBucket
    _record_unimplemented("torch.distributed.GradBucket",
                          "invent a gradient bucket with no native storage or reduction")

    c10d = _modules.get("torch.distributed.distributed_c10d")
    if c10d is None:
        c10d = _types.ModuleType("torch.distributed.distributed_c10d")
        _modules["torch.distributed.distributed_c10d"] = c10d
    for name in dir(dist):
        if not name.startswith("__"):
            setattr(c10d, name, getattr(dist, name))
    c10d.is_xccl_available = _api_c10d_is_xccl_available
    c10d.is_nccl_available = dist.is_nccl_available
    c10d.is_gloo_available = dist.is_gloo_available
    c10d.is_mpi_available = dist.is_mpi_available
    c10d.is_ucc_available = dist.is_ucc_available
    c10d.ProcessGroup = dist.ProcessGroup
    c10d._get_default_group = _api_c10d_get_default_group
    c10d._get_default_store = _api_c10d_get_default_store
    c10d.Work = _JittorWork
    # and its public alias on `torch.distributed`: vLLM's diffusion
    # GroupCoordinator annotates `list[torch.distributed.Work]`, which is
    # evaluated at import time.
    dist.Work = _JittorWork
    c10d.default_pg_timeout = getattr(c10d, "default_pg_timeout", None)
    c10d._get_default_timeout = _api_c10d_get_default_timeout
    c10d._unregister_process_group = _api_c10d_unregister_process_group
    c10d._register_process_group = _api_c10d_register_process_group
    c10d._resolve_process_group = _api_c10d_resolve_process_group
    c10d.ProcessGroupGloo = _JittorProcessGroup
    c10d.ProcessGroupNCCL = _JittorProcessGroup
    c10d._world = _types.SimpleNamespace(
        default_pg=world_group,
        pg_map=pg_map,
        pg_names={},
        pg_group_ranks={},
    )
    dist.distributed_c10d = c10d

    rpc = _modules.get("torch.distributed.rpc")
    if rpc is None:
        rpc = _types.ModuleType("torch.distributed.rpc")
        _modules["torch.distributed.rpc"] = rpc
    rpc.__path__ = getattr(rpc, "__path__", [])
    rpc.is_available = _api_rpc_is_available
    rpc.init_rpc = _api_rpc_init_rpc
    rpc.shutdown = _api_rpc_shutdown
    rpc_api = _modules.get("torch.distributed.rpc.api")
    if rpc_api is None:
        rpc_api = _types.ModuleType("torch.distributed.rpc.api")
        _modules["torch.distributed.rpc.api"] = rpc_api
    rpc_api._require_initialized = _api_rpc_require_initialized
    rpc_api._is_initialized = _api_rpc_is_initialized
    rpc_api.init_rpc = _api_rpc_init_rpc
    rpc_api.shutdown = _api_rpc_shutdown
    rpc.api = rpc_api
    dist.rpc = rpc

    optim = _modules.get("torch.distributed.optim")
    if optim is None:
        optim = _types.ModuleType("torch.distributed.optim")
        _modules["torch.distributed.optim"] = optim
    optim.ZeroRedundancyOptimizer = ZeroRedundancyOptimizer
    dist.optim = optim


    dist.nn.all_reduce = _autograd_all_reduce
    _modules["torch.distributed.nn"] = dist.nn

    symmetric_memory = _modules.get("torch.distributed._symmetric_memory")
    if symmetric_memory is None:
        symmetric_memory = _types.ModuleType(
            "torch.distributed._symmetric_memory")
        _modules[symmetric_memory.__name__] = symmetric_memory

    symmetric_memory.enable_symm_mem_for_group = _symmetric_memory_unavailable
    symmetric_memory.is_symm_mem_enabled_for_group = _api_symmetric_memory_is_symm_mem_enabled_for_group
    symmetric_memory.rendezvous = _symmetric_memory_unavailable
    symmetric_memory.empty = _symmetric_memory_unavailable
    dist._symmetric_memory = symmetric_memory

    futures = _modules.get("torch.futures")
    if futures is None:
        futures = _types.ModuleType("torch.futures")
        _modules["torch.futures"] = futures
    futures.Future = Future
    futures.collect_all = _futures_collect_all
    futures.wait_all = _futures_wait_all
    g.futures = futures
    if not hasattr(g, "Future"):
        g.Future = Future

    checkpoint = dist.checkpoint
    checkpoint.__path__ = getattr(checkpoint, "__path__", [])
    checkpoint.FileSystemReader = FileSystemReader
    checkpoint.FileSystemWriter = FileSystemWriter
    checkpoint.DefaultSavePlanner = DefaultSavePlanner
    checkpoint.DefaultLoadPlanner = DefaultLoadPlanner
    checkpoint.CheckpointException = _checkpoint_meta.CheckpointException
    checkpoint.Metadata = _checkpoint_meta.Metadata
    checkpoint.MetadataIndex = _checkpoint_meta.MetadataIndex
    checkpoint.TensorStorageMetadata = _checkpoint_meta.TensorStorageMetadata
    checkpoint.BytesStorageMetadata = _checkpoint_meta.BytesStorageMetadata
    checkpoint.ChunkStorageMetadata = _checkpoint_meta.ChunkStorageMetadata
    checkpoint.TensorProperties = _checkpoint_meta.TensorProperties
    checkpoint.StorageMeta = _checkpoint_meta.StorageMeta
    checkpoint.load_state_dict = _checkpoint_io.load_state_dict
    checkpoint.save_state_dict = _checkpoint_io.save_state_dict
    checkpoint.load = _checkpoint_io.load
    checkpoint.save = _checkpoint_io.save
    checkpoint_meta_mod = _types.ModuleType("torch.distributed.checkpoint.metadata")
    checkpoint_meta_mod.Metadata = _checkpoint_meta.Metadata
    checkpoint_meta_mod.MetadataIndex = _checkpoint_meta.MetadataIndex
    checkpoint_meta_mod.TensorStorageMetadata = _checkpoint_meta.TensorStorageMetadata
    checkpoint_meta_mod.BytesStorageMetadata = _checkpoint_meta.BytesStorageMetadata
    checkpoint_meta_mod.ChunkStorageMetadata = _checkpoint_meta.ChunkStorageMetadata
    checkpoint_meta_mod.TensorProperties = _checkpoint_meta.TensorProperties
    checkpoint_meta_mod.StorageMeta = _checkpoint_meta.StorageMeta
    checkpoint_meta_mod._MEM_FORMAT_ENCODING = _checkpoint_meta._MEM_FORMAT_ENCODING
    checkpoint_api_mod = _types.ModuleType("torch.distributed.checkpoint.api")
    checkpoint_api_mod.CheckpointException = _checkpoint_meta.CheckpointException
    checkpoint_sd = _types.ModuleType("torch.distributed.checkpoint.state_dict")
    checkpoint_sd.StateDictOptions = StateDictOptions
    checkpoint_sd.get_model_state_dict = _get_model_state_dict
    checkpoint_sd.set_model_state_dict = _set_model_state_dict
    checkpoint_sd.get_optimizer_state_dict = get_optimizer_state_dict
    checkpoint_sd.set_optimizer_state_dict = set_optimizer_state_dict
    checkpoint_sd.get_state_dict = _api_checkpoint_sd_get_state_dict
    checkpoint_sd.set_state_dict = _api_checkpoint_sd_set_state_dict
    checkpoint_stateful = _modules.get("torch.distributed.checkpoint.stateful")
    if checkpoint_stateful is None:
        checkpoint_stateful = _types.ModuleType(
            "torch.distributed.checkpoint.stateful")
        _modules[checkpoint_stateful.__name__] = checkpoint_stateful
    if not hasattr(checkpoint_stateful, "Stateful"):
        checkpoint_stateful.Stateful = _checkpoint_io.Stateful
    checkpoint_planner = _types.ModuleType("torch.distributed.checkpoint.default_planner")
    checkpoint_planner.DefaultSavePlanner = DefaultSavePlanner
    checkpoint_planner.DefaultLoadPlanner = DefaultLoadPlanner
    checkpoint_fs = _types.ModuleType("torch.distributed.checkpoint.filesystem")
    checkpoint_fs.FileSystemReader = FileSystemReader
    checkpoint_fs.FileSystemWriter = FileSystemWriter
    checkpoint_fs._StorageInfo = _checkpoint_meta._StorageInfo
    checkpoint_fs.SerializationFormat = SerializationFormat
    checkpoint_fs._write_item = _api_checkpoint_fs_write_item
    _record_unimplemented('torch.distributed.checkpoint.filesystem._write_item', _dcp_save_effect, _dcp_hint)
    _modules["torch.distributed.checkpoint"] = checkpoint
    _modules["torch.distributed.checkpoint.metadata"] = checkpoint_meta_mod
    _modules["torch.distributed.checkpoint.api"] = checkpoint_api_mod
    _modules["torch.distributed.checkpoint.state_dict"] = checkpoint_sd
    _modules["torch.distributed.checkpoint.stateful"] = checkpoint_stateful
    _modules["torch.distributed.checkpoint.filesystem"] = checkpoint_fs
    _modules["torch.distributed.checkpoint.default_planner"] = checkpoint_planner
    checkpoint.metadata = checkpoint_meta_mod
    checkpoint.api = checkpoint_api_mod
    checkpoint.default_planner = checkpoint_planner
    checkpoint.state_dict = checkpoint_sd
    checkpoint.stateful = checkpoint_stateful
    checkpoint.filesystem = checkpoint_fs

    shard = dist._shard
    shard.__path__ = getattr(shard, "__path__", [])
    sharded_tensor = _types.ModuleType("torch.distributed._shard.sharded_tensor")
    sharded_tensor.ShardedTensor = ShardedTensor
    sharded_tensor.init_from_local_shards = _api_sharded_tensor_init_from_local_shards
    sharded_tensor.empty = _api_sharded_tensor_empty
    shard.sharded_tensor = sharded_tensor
    _modules["torch.distributed._shard"] = shard
    _modules["torch.distributed._shard.sharded_tensor"] = sharded_tensor
    for _sub in ("api", "metadata", "reshard", "shard"):
        _m = _types.ModuleType("torch.distributed._shard.sharded_tensor." + _sub)
        _m.ShardedTensor = ShardedTensor
        _modules[_m.__name__] = _m

    dist.Store = Store
    dist.HashStore = HashStore
    dist.TCPStore = TCPStore
    dist.FileStore = FileStore
    dist.PrefixStore = PrefixStore
    for name in ("Store", "HashStore", "TCPStore", "FileStore", "PrefixStore"):
        setattr(c10d, name, getattr(dist, name))
        setattr(g._C._distributed_c10d, name, getattr(dist, name))

    # `torch._C._distributed_c10d` is the extension module the public names come
    # from, and callers reach for them there as well as on `torch.distributed`:
    # `op=torch._C._distributed_c10d.ReduceOp.SUM` is a default argument in
    # vLLM's diffusion GroupCoordinator signature, evaluated at class-definition
    # time. The stub carried only `Reducer`, so importing vllm_omni's H3
    # pipeline raised AttributeError.
    for name in ("Backend", "P2POp", "ReduceOp", "RedOpType", "ProcessGroup"):
        value = getattr(dist, name, None)
        if value is not None and not hasattr(g._C._distributed_c10d, name):
            setattr(g._C._distributed_c10d, name, value)


    rendezvous_mod = _modules.get("torch.distributed.rendezvous")
    if rendezvous_mod is None:
        rendezvous_mod = _RendezvousModule("torch.distributed.rendezvous")
        _modules[rendezvous_mod.__name__] = rendezvous_mod
    elif not isinstance(rendezvous_mod, _RendezvousModule):
        rendezvous_mod.__class__ = _RendezvousModule


    rendezvous_mod.rendezvous = _rendezvous
    dist.rendezvous = rendezvous_mod

    if not hasattr(g, "_C"):
        g._C = _CNS()
    g._C._current_graph_task_id = _current_graph_task_id
    g._C._will_engine_execute_node = _api_will_engine_execute_node
    _install_fsdp2_distributed(dist, g, registry=registry)
    g.distributed = dist
    register_api_bindings(dist, "torch.distributed",
        ("is_available", "is_backend_available", "is_nccl_available", "is_gloo_available",
         "is_mpi_available", "is_ucc_available", "is_initialized", "get_rank",
         "get_world_size", "init_process_group", "destroy_process_group", "get_backend",
         "Backend", "P2POp", "ReduceOp", "ProcessGroup", "barrier", "all_reduce",
         "all_gather", "all_gather_into_tensor", "reduce_scatter",
         "reduce_scatter_tensor", "broadcast", "all_gather_object",
         "broadcast_object_list", "gather_object", "new_group",
         "new_subgroups_by_enumeration", "get_global_rank", "get_group_rank", "get_process_group_ranks",
         "get_node_local_rank",
         "Store", "HashStore", "TCPStore", "FileStore", "PrefixStore"),
        Fidelity.APPROXIMATE,
        "Reuses native ProcessGroup, store and collective owners; group, reduction "
        "and backend capability limits apply. Gloo CPU work progresses "
        "asynchronously. Work boxing and stream events are unavailable.")
    register_api_bindings(dist, "torch.distributed", ("GradBucket",),
        Fidelity.UNIMPLEMENTED, "Importable type; construction refuses unavailable native DDP buckets")
    register_api_bindings(dist, "torch.distributed",
        ("send", "recv", "isend", "irecv", "batch_isend_irecv"),
        Fidelity.APPROXIMATE,
        "Gloo supports tagged CPU transfers and any-source receive. NCCL "
        "requires contiguous CUDA tensors, matches by peer and issue order "
        "and submits batched transfers in one NCCL group.")
    register_api_bindings(dist.nn, "torch.distributed.nn", ("all_reduce",),
        Fidelity.APPROXIMATE, "Native differentiable sum/mean or selected group's native reduction")
    register_api_bindings(futures, "torch.futures", ("Future",),
        Fidelity.APPROXIMATE, "Synchronous result holder; callbacks run immediately")
    register_api_bindings(join_mod, "torch.distributed.algorithms.join",
        ("Join", "Joinable", "JoinHook"), Fidelity.UNIMPLEMENTED,
        "Import-compatible context and hooks do not implement uneven-input communication")
    register_api_bindings(checkpoint, "torch.distributed.checkpoint",
        ("load_state_dict", "save_state_dict", "load", "save", "FileSystemReader", "FileSystemWriter"),
        Fidelity.APPROXIMATE,
        "Default filesystem plan only: each rank writes its own shards with "
        "torch.save under <checkpoint_id>/<rank>/, rank 0 writes .metadata, "
        "and load reads the same rank layout; planner=, storage_*=, async "
        "staging, deduplication and resharding across world sizes are refused")
    register_api_bindings(checkpoint_planner, "torch.distributed.checkpoint.default_planner",
        ("DefaultSavePlanner", "DefaultLoadPlanner"), Fidelity.UNIMPLEMENTED,
        "Import-compatible names; construction refuses unavailable sharded checkpoint planning")
    register_api_bindings(checkpoint_sd, "torch.distributed.checkpoint.state_dict",
        ("StateDictOptions", "get_model_state_dict", "set_model_state_dict", "get_state_dict", "set_state_dict",
         "get_optimizer_state_dict", "set_optimizer_state_dict"),
        Fidelity.APPROXIMATE, "FQN optimizer state and parameter groups, FULL FSDP provider transforms, "
        "CPU offload, flatten, rank-zero broadcast, strict optimizer loading and submodule selection; "
        "FULL plus flatten loading is explicitly unsupported")
    register_api_bindings(rendezvous_mod, "torch.distributed.rendezvous", ("rendezvous",),
        Fidelity.APPROXIMATE, "Delegates supported URL, rank, world-size and timeout handling to native stores")
    register_api_bindings(c10d, "torch.distributed.distributed_c10d",
        ("is_xccl_available", "_get_default_group", "_get_default_store", "_get_default_timeout",
         "_resolve_process_group", "ProcessGroup", "ProcessGroupGloo", "ProcessGroupNCCL", "Work"),
        Fidelity.APPROXIMATE, "Exposes installation-owned WORLD/store and native group/work identities")
    register_api_bindings(c10d, "torch.distributed.distributed_c10d",
        ("_register_process_group", "_unregister_process_group"), Fidelity.UNIMPLEMENTED,
        "Named registration hooks are import-compatible no-ops")
    register_api_bindings(rpc, "torch.distributed.rpc", ("is_available", "init_rpc", "shutdown"),
        Fidelity.UNIMPLEMENTED, "RPC transport is unavailable; initialization/shutdown are placeholders")
    register_api_bindings(symmetric_memory, "torch.distributed._symmetric_memory",
        ("enable_symm_mem_for_group", "is_symm_mem_enabled_for_group", "rendezvous", "empty"),
        Fidelity.UNIMPLEMENTED, "Symmetric memory allocation and rendezvous are unavailable")
    register_api_bindings(sharded_tensor, "torch.distributed._shard.sharded_tensor",
        ("ShardedTensor", "init_from_local_shards", "empty"), Fidelity.UNIMPLEMENTED,
        "Placeholder type and local tensor/first-shard returns do not implement sharded storage")
    register_api_bindings(dist, "torch.distributed", ("DeviceMesh", "init_device_mesh"),
        Fidelity.UNIMPLEMENTED if dist.DeviceMesh is _DeviceMesh else Fidelity.APPROXIMATE,
        "Uses the installed mesh owner; the fallback only describes a singleton mesh")


def install(ctx):
    _install_distributed(ctx.jittor_module, ctx.registry)
