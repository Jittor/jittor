"""DeviceMesh and DTensor compatibility types and factories."""
import types

import numpy as np

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from . import common
from ..diagnostics import EXPECTED, swallowed


class DeviceMesh:
    """A rank matrix whose axes own real native process groups."""

    def __init__(self, device_type=None, mesh=None, *, mesh_dim_names=None,
                 _init_backend=True, **kwargs):
        self.device_type = device_type or ("cuda" if getattr(jt, "has_cuda", 0) else "cpu")
        if not isinstance(self.device_type, str):
            self.device_type = getattr(self.device_type, "type", "cpu")
        if hasattr(mesh, "numpy"):
            mesh = mesh.numpy()
        ranks = np.asarray([0] if mesh is None else mesh)
        if ranks.ndim == 0 or ranks.size == 0 or ranks.dtype.kind not in "iu":
            raise ValueError("DeviceMesh expects a nonempty integer rank array")
        if len(set(int(v) for v in ranks.flat)) != ranks.size:
            raise ValueError("DeviceMesh ranks must be unique")
        if np.any(ranks < 0) or np.any(ranks >= common._world_size()):
            raise ValueError("DeviceMesh rank is outside the distributed world")
        self.mesh = ranks.astype(np.int64, copy=True)
        self.mesh.setflags(write=False)
        self.shape = self.mesh.shape
        self.ndim = self.mesh.ndim
        self.mesh_dim_names = tuple(mesh_dim_names) if mesh_dim_names is not None else None
        if self.mesh_dim_names is not None and (
                len(self.mesh_dim_names) != self.ndim
                or len(set(self.mesh_dim_names)) != self.ndim):
            raise ValueError("mesh_dim_names must uniquely name every mesh dimension")
        self._root = self
        self._root_axes = tuple(range(self.ndim))
        self._group_cache = {}
        #: Flattened submeshes registered by ``_flatten(mesh_dim_name=...)``.
        #: Torch's DeviceMesh keeps these on the root so a later
        #: ``world_mesh["dp_cp"]`` resolves the mesh the caller built earlier;
        #: the 3D-parallel example uses exactly that pattern.
        self._flatten_meshes = {}
        self._init_backend = bool(_init_backend)
        # All world ranks create every group in the same order, including
        # nonmembers. Native NCCL/HCCL creation shares this ordering contract.
        for axis in range(self.ndim):
            self._axis_groups((axis,))

    def _axis_groups(self, axes):
        from jittor.distributed.process_group import ProcessGroup, get_default_group

        root = self._root
        axes = tuple(axes)
        fixed = tuple(i for i in range(root.ndim) if i not in axes)
        ordered = root.mesh.transpose(fixed + axes)
        width = common._prod(root.shape[i] for i in axes)
        groups = []
        for row in ordered.reshape((-1, width)):
            ranks = tuple(int(v) for v in row)
            group = root._group_cache.get(ranks)
            if group is None:
                if ranks == tuple(range(common._world_size())):
                    group = get_default_group()
                else:
                    group = ProcessGroup(ranks, name="mesh_" + "_".join(map(str, ranks)))
                    if root._init_backend:
                        group._create_backend_communicator()
                root._group_cache[ranks] = group
            groups.append((ranks, group))
        return groups

    def _dim(self, dim):
        if isinstance(dim, str):
            if self.mesh_dim_names is None or dim not in self.mesh_dim_names:
                raise KeyError("unknown mesh dimension %r" % (dim,))
            return self.mesh_dim_names.index(dim)
        dim = int(dim)
        if not 0 <= dim < self.ndim:
            raise IndexError("mesh dimension out of range")
        return dim

    def __repr__(self):
        return "DeviceMesh(device_type=%r, mesh=%r, mesh_dim_names=%r)" % (
            self.device_type, self.mesh.tolist(), self.mesh_dim_names)

    def __getitem__(self, key):
        if isinstance(key, str):
            flattened = getattr(self._root, "_flatten_meshes", {}).get(key)
            if flattened is not None:
                return flattened
        keys = key if isinstance(key, (tuple, list)) else (key,)
        dims = tuple(self._dim(k) for k in keys)
        if not dims or len(set(dims)) != len(dims):
            raise ValueError("mesh selection needs distinct dimensions")
        axes = tuple(self._root_axes[d] for d in dims)
        groups = self._axis_groups(axes)
        rank = common._rank()
        selected = next((ranks for ranks, _ in groups if rank in ranks), None)
        if selected is None:
            raise RuntimeError("current rank is not a member of this mesh")
        result = object.__new__(DeviceMesh)
        result.device_type = self.device_type
        result.shape = tuple(self.shape[d] for d in dims)
        result.ndim = len(dims)
        result.mesh = np.asarray(selected, dtype=np.int64).reshape(result.shape)
        result.mesh.setflags(write=False)
        result.mesh_dim_names = (tuple(self.mesh_dim_names[d] for d in dims)
                                if self.mesh_dim_names is not None else None)
        result._root = self._root
        result._root_axes = axes
        return result

    def size(self, dim=None, *, mesh_dim=None):
        dim = mesh_dim if mesh_dim is not None else dim
        return int(self.mesh.size) if dim is None else int(self.shape[self._dim(dim)])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get_rank(self):
        return common._rank()

    def get_local_rank(self, mesh_dim=None):
        return self.get_group(mesh_dim).rank()

    def get_group(self, mesh_dim=None):
        if mesh_dim is None:
            if self.ndim != 1:
                raise RuntimeError("mesh_dim is required for a multidimensional mesh")
            mesh_dim = 0
        axis = self._root_axes[self._dim(mesh_dim)]
        for ranks, group in self._axis_groups((axis,)):
            if common._rank() in ranks:
                return group
        raise RuntimeError("current rank is not a member of this mesh")

    def get_all_groups(self):
        return [self.get_group(dim) for dim in range(self.ndim)]

    def get_coordinate(self):
        coordinates = np.argwhere(self.mesh == common._rank())
        return coordinates[0].tolist() if len(coordinates) else None

    def _flatten(self, mesh_dim_name=None):
        groups = self._axis_groups(self._root_axes)
        rank = common._rank()
        selected = next((ranks for ranks, _ in groups if rank in ranks), None)
        if selected is None:
            raise RuntimeError("current rank is not a member of this mesh")
        result = DeviceMesh.from_group(
            next(group for ranks, group in groups if rank in ranks),
            self.device_type, mesh=selected,
            mesh_dim_names=(mesh_dim_name,) if mesh_dim_name else None)
        if mesh_dim_name:
            root = self._root
            flattened = getattr(root, "_flatten_meshes", None)
            if flattened is None:
                flattened = root._flatten_meshes = {}
            flattened[mesh_dim_name] = result
        return result

    @classmethod
    def from_group(cls, group, device_type=None, mesh=None, mesh_dim_names=None, **kwargs):
        if isinstance(group, (tuple, list)):
            raise NotImplementedError("from_group currently accepts one process group")
        ranks = (tuple(range(common._world_size())) if group.ranks is None
                 else group.ranks)
        if mesh is not None and tuple(np.asarray(mesh).reshape(-1)) != tuple(ranks):
            raise ValueError("mesh ranks must match the supplied process group")
        result = cls(device_type, ranks, mesh_dim_names=mesh_dim_names,
                     _init_backend=False)
        result._group_cache[tuple(ranks)] = group
        return result


def init_device_mesh(device_type=None, mesh_shape=None, *, mesh_dim_names=None, **kwargs):
    shape = tuple(int(v) for v in (mesh_shape or (1,)))
    if not shape or any(v <= 0 for v in shape):
        raise ValueError("mesh_shape must have positive dimensions")
    return DeviceMesh(
        device_type=device_type, mesh=np.arange(common._prod(shape)).reshape(shape),
        mesh_dim_names=mesh_dim_names, **kwargs)

class Placement:
    def is_shard(self):
        return isinstance(self, Shard)

    def is_replicate(self):
        return isinstance(self, Replicate)

    def is_partial(self):
        return isinstance(self, Partial)

    def __eq__(self, other):
        return type(self) is type(other) and self.__dict__ == getattr(other, "__dict__", {})

    def __hash__(self):
        return hash((type(self), tuple(sorted(self.__dict__.items()))))


class Replicate(Placement):
    def __repr__(self):
        return "Replicate()"


class Shard(Placement):
    def __init__(self, dim=0):
        self.dim = int(dim)

    def __repr__(self):
        return "Shard(dim=%s)" % self.dim


class _StridedShard(Shard):
    """Strided sharding placement matching PyTorch's ``_StridedShard``."""

    def __init__(self, dim=0, *, split_factor=1):
        super().__init__(dim)
        split_factor = int(split_factor)
        if split_factor < 1:
            raise ValueError(
                "_StridedShard split_factor must be >= 1, got %d" % split_factor
            )
        self.split_factor = split_factor

    def __repr__(self):
        return "_StridedShard(dim=%s, sf=%s)" % (self.dim, self.split_factor)


class Partial(Placement):
    def __init__(self, reduce_op="sum"):
        self.reduce_op = reduce_op

    def __repr__(self):
        return "Partial(reduce_op=%r)" % self.reduce_op


def _full_tensor(dtensor, *args, **kwargs):
    """Reassemble a DTensor's global value from its shards.

    This used to `return self._local_tensor`: on N ranks every rank got its own
    1/N slice back and computed the rest of the program on a fraction of the
    weights, with the right shape only when the placement happened to be
    Replicate.  Replicated placements really are the identity, so those stay
    exact; a genuinely sharded tensor needs an all-gather that jittor's
    DTensor layer does not have.
    """
    local = getattr(dtensor, "_local_tensor", dtensor)
    placements = tuple(getattr(dtensor, "placements", None)
                       or getattr(dtensor, "_dtensor_placements", None)
                       or (Replicate(),))
    if common._world_size() <= 1:
        return local
    if all(p.is_replicate() for p in placements):
        return local
    from ..stub_policy import unimplemented
    return unimplemented(
        "DTensor.full_tensor (placements=%s)"
        % ", ".join(repr(p) for p in placements),
        "return this rank's LOCAL SHARD as if it were the full tensor, so "
        "every rank computes with 1/%d of the weights and no error is raised"
        % common._world_size(),
        "Jittor's DTensor layer has no cross-rank all-gather yet (task 7.13).",
        stub_result=local)


class _DTensorSizeMethod:
    """Expose global DTensor dimensions while storage keeps its local shape."""

    def __init__(self, shape):
        self.shape = tuple(int(dim) for dim in shape)

    def __call__(self, dim=None):
        if dim is None:
            return self.shape
        dim = int(dim)
        if dim < 0:
            dim += len(self.shape)
        if dim < 0 or dim >= len(self.shape):
            raise IndexError("dimension out of range")
        return self.shape[dim]


def _split_ranges(length, parts):
    base = (length + parts - 1) // parts
    ranges = []
    start = 0
    for _ in range(parts):
        end = min(start + base, length)
        ranges.append((start, end))
        start = end
    return ranges


def _infer_global_shape(local_shape, mesh, placements):
    shape = [int(d) for d in local_shape]
    mesh_arr = np.asarray(mesh.mesh)
    for mesh_dim, placement in enumerate(placements):
        if isinstance(placement, Shard) and mesh_dim < mesh_arr.ndim:
            dim = int(placement.dim)
            if dim < 0:
                dim += len(shape)
            if 0 <= dim < len(shape):
                shape[dim] *= int(mesh_arr.shape[mesh_dim])
    return tuple(shape)


def _all_gather_shard_to_full(local, mesh, placement, global_shape, shape_inferred=False):
    from jittor import distributed as _dist
    if not _dist.is_initialized():
        raise NotImplementedError(
            "DTensor.redistribute across multiple ranks requires an initialized process group"
        )
    mesh_ranks = np.asarray(mesh.mesh).reshape(-1)
    world_size = int(mesh_ranks.size)
    dim = int(placement.dim)
    if dim < 0:
        dim += len(global_shape)
    if dim < 0 or dim >= len(global_shape):
        raise IndexError("Shard dimension out of range")
    dim_size = int(global_shape[dim])
    split_factor = int(getattr(placement, "split_factor", 1))
    outer_blocks = _split_ranges(dim_size, split_factor)
    rank_lengths = [0] * world_size
    block_subranges = []
    for s0, e0 in outer_blocks:
        subs = _split_ranges(e0 - s0, world_size)
        block_subranges.append(subs)
        for r, (rs, re) in enumerate(subs):
            rank_lengths[r] += max(0, re - rs)
    from jittor._core.var import device_scope_like
    group = mesh.get_group()
    local_shape = tuple(int(d) for d in local.shape)
    expected_ndim = len(global_shape)
    # Exchange rank ndims and local shapes collectively before raising so no rank
    # can deadlock waiting in all_gather while another rank raises locally.
    with device_scope_like(local, prefer_reference=True):
        local_ndim_var = jt.array([len(local_shape)], dtype="int64")
        gathered_ndims = _dist.all_gather(local_ndim_var, group=group)
    actual_ndims = [int(v) for v in gathered_ndims.numpy().reshape(-1)]
    if len(actual_ndims) != world_size or any(nd != expected_ndim for nd in actual_ndims):
        raise ValueError(
            f"DTensor local ranks {actual_ndims} do not match global shape {global_shape}"
        )
    with device_scope_like(local, prefer_reference=True):
        local_shape_var = jt.array(list(local_shape), dtype="int64").unsqueeze(0)
        gathered_shapes = _dist.all_gather(local_shape_var, group=group)
    all_shapes = [
        tuple(int(v) for v in row)
        for row in gathered_shapes.numpy().reshape((world_size, expected_ndim))
    ]
    for r, r_shape in enumerate(all_shapes):
        for axis, expected_size in enumerate(global_shape):
            if axis != dim and r_shape[axis] != int(expected_size):
                raise ValueError(
                    f"DTensor rank {r} local shape {r_shape} disagrees with "
                    f"global shape {global_shape} on non-sharded axis {axis}"
                )
    actual_lengths = [r_shape[dim] for r_shape in all_shapes]
    cur_len = local_shape[dim]
    if shape_inferred and len(set(actual_lengths)) > 1:
        raise ValueError(
            "DTensor.from_local(..., shape=None) cannot redistribute uneven shards "
            f"{actual_lengths} along dim {dim}; specify an explicit global shape"
        )
    if actual_lengths != rank_lengths:
        raise ValueError(
            f"DTensor local shard lengths {actual_lengths} along dim {dim} do not match "
            f"expected lengths {rank_lengths} for global shape {global_shape}"
        )
    max_len = max(rank_lengths) if rank_lengths else 0
    if cur_len < max_len:
        pad_shape = list(local.shape)
        pad_shape[dim] = max_len - cur_len
        with device_scope_like(local, prefer_reference=True):
            pad = jt.zeros(pad_shape, dtype=local.dtype)
            padded = jt.concat([local, pad], dim=dim)
    else:
        padded = local
    gathered = _dist.all_gather(padded.unsqueeze(0), group=group)
    rank_shards = []
    for r in range(world_size):
        sl = [slice(None)] * len(global_shape)
        sl[dim] = slice(0, rank_lengths[r])
        rank_shards.append(gathered[r][tuple(sl)])
    cursors = [0] * world_size
    ordered = []
    for subs in block_subranges:
        for r, (rs, re) in enumerate(subs):
            seg = re - rs
            if seg > 0:
                sl = [slice(None)] * len(global_shape)
                sl[dim] = slice(cursors[r], cursors[r] + seg)
                ordered.append(rank_shards[r][tuple(sl)])
                cursors[r] += seg
    if not ordered:
        sl = [slice(None)] * len(global_shape)
        sl[dim] = slice(0, 0)
        return jt.Var.copy(local[tuple(sl)])
    return jt.concat(ordered, dim=dim) if len(ordered) > 1 else jt.Var.copy(ordered[0])


def _redistribute_dtensor(dtensor, device_mesh=None, placements=None):
    src_mesh = getattr(dtensor, "_dtensor_device_mesh", getattr(dtensor, "device_mesh", None))
    src_pls = tuple(getattr(dtensor, "_dtensor_placements", getattr(dtensor, "placements", (Replicate(),))))
    local = getattr(dtensor, "_local_tensor", dtensor)
    shape_inferred = bool(getattr(dtensor, "_dtensor_shape_inferred", False))
    src_global_shape = tuple(
        getattr(
            dtensor,
            "_dtensor_global_shape",
            _infer_global_shape(local.shape, src_mesh, src_pls) if src_mesh is not None else tuple(int(d) for d in local.shape),
        )
    )
    dst_mesh = src_mesh if device_mesh is None else device_mesh
    dst_pls = src_pls if placements is None else tuple(placements)

    same_mesh = (
        src_mesh is dst_mesh
        or (
            src_mesh is not None
            and dst_mesh is not None
            and src_mesh.device_type == dst_mesh.device_type
            and np.array_equal(np.asarray(src_mesh.mesh), np.asarray(dst_mesh.mesh))
        )
    )
    if same_mesh and dst_pls == src_pls:
        return _mark_dtensor(jt.Var.copy(local), dst_mesh, dst_pls, src_global_shape)
    if not same_mesh or dst_mesh is None or dst_mesh.ndim != 1 or len(src_pls) != 1 or len(dst_pls) != 1:
        raise NotImplementedError(
            "DTensor.redistribute currently supports single-axis redistribution on the same mesh"
        )
    if any(isinstance(p, Partial) for p in src_pls + dst_pls):
        raise NotImplementedError("DTensor.redistribute does not support Partial placements")

    world_size = int(np.asarray(dst_mesh.mesh).size)
    if world_size <= 1:
        return _mark_dtensor(jt.Var.copy(local), dst_mesh, dst_pls, src_global_shape)

    src_p = src_pls[0]
    dst_p = dst_pls[0]
    if isinstance(src_p, Replicate):
        full = local
    elif isinstance(src_p, Shard):
        full = _all_gather_shard_to_full(
            local, src_mesh, src_p, src_global_shape, shape_inferred=shape_inferred
        )
    else:
        raise NotImplementedError(f"DTensor.redistribute does not support source placement {src_p!r}")

    if isinstance(dst_p, Replicate):
        return _mark_dtensor(jt.Var.copy(full), dst_mesh, dst_pls, src_global_shape)
    if isinstance(dst_p, Shard):
        return distribute_tensor(full, dst_mesh, dst_pls, src_data_rank=None)
    raise NotImplementedError(f"DTensor.redistribute does not support target placement {dst_p!r}")


def _mark_dtensor(tensor, device_mesh=None, placements=None, global_shape=None):
    mesh = device_mesh or DeviceMesh(
        "cuda" if getattr(jt, "has_cuda", 0) else "cpu", (0,))
    pls = tuple(placements or (Replicate(),))
    object.__setattr__(tensor, "_dtensor_device_mesh", mesh)
    object.__setattr__(tensor, "_dtensor_placements", pls)
    object.__setattr__(tensor, "device_mesh", mesh)
    object.__setattr__(tensor, "placements", pls)
    shape_inferred = global_shape is None
    shape = (
        _infer_global_shape(tensor.shape, mesh, pls)
        if shape_inferred
        else tuple(int(dim) for dim in global_shape)
    )
    object.__setattr__(tensor, "_dtensor_global_shape", shape)
    object.__setattr__(tensor, "_dtensor_shape_inferred", shape_inferred)
    object.__setattr__(tensor, "size", _DTensorSizeMethod(shape))
    object.__setattr__(tensor, "_spec", types.SimpleNamespace(mesh=mesh, placements=pls))
    if not callable(getattr(tensor, "to_local", None)):
        object.__setattr__(tensor, "to_local", types.MethodType(lambda self, *a, **k: self, tensor))
    if not callable(getattr(tensor, "full_tensor", None)):
        object.__setattr__(tensor, "full_tensor",
                           types.MethodType(_full_tensor, tensor))
    if not callable(getattr(tensor, "redistribute", None)):
        def _redistribute(self, device_mesh=None, placements=None, **kwargs):
            return _redistribute_dtensor(self, device_mesh=device_mesh, placements=placements)
        object.__setattr__(tensor, "redistribute", types.MethodType(_redistribute, tensor))
    return tensor


class _DTensorMeta(type):
    def __instancecheck__(cls, obj):
        return hasattr(obj, "_dtensor_placements") or type.__instancecheck__(cls, obj)


class DTensor(metaclass=_DTensorMeta):
    def __init__(self, local_tensor, device_mesh=None, placements=None, **kwargs):
        self._local_tensor = local_tensor
        self.device_mesh = device_mesh or DeviceMesh(
            "cuda" if getattr(jt, "has_cuda", 0) else "cpu", (0,))
        self.placements = tuple(placements or (Replicate(),))
        self._spec = types.SimpleNamespace(mesh=self.device_mesh, placements=self.placements)

    @staticmethod
    def from_local(local_tensor, device_mesh=None, placements=None, run_check=False,
                   shape=None, stride=None, grad_placements=None, **kwargs):
        return _mark_dtensor(local_tensor, device_mesh, placements, global_shape=shape)

    def to_local(self, *args, **kwargs):
        return self._local_tensor

    def full_tensor(self, *args, **kwargs):
        return _full_tensor(self, *args, **kwargs)

    def redistribute(self, device_mesh=None, placements=None, **kwargs):
        return _redistribute_dtensor(self, device_mesh=device_mesh, placements=placements)

    def __getattr__(self, name):
        return getattr(self._local_tensor, name)

    def __array__(self, dtype=None, copy=None):
        return self._local_tensor.__array__(dtype=dtype, copy=copy)


def distribute_tensor(tensor, device_mesh=None, placements=None, src_data_rank=0, **kwargs):
    mesh = device_mesh or DeviceMesh(
        "cuda" if getattr(jt, "has_cuda", 0) else "cpu", (0,))
    placement_values = tuple(placements or (Replicate(),))
    global_shape = tuple(int(dim) for dim in tensor.shape)
    shard_placements = [value for value in placement_values if isinstance(value, Shard)]
    if not shard_placements:
        if any(isinstance(value, Partial) for value in placement_values):
            raise NotImplementedError("DTensor Partial placement is not supported")
        if mesh.ndim != 1 or len(placement_values) != 1 or not isinstance(
                placement_values[0], Replicate):
            raise NotImplementedError(
                "DTensor replication currently supports one mesh axis")
        mesh_ranks = np.asarray(mesh.mesh).reshape(-1)
        if common._rank() not in mesh_ranks:
            raise RuntimeError("current rank is not a member of the DTensor mesh")
        if src_data_rank is not None:
            src_idx = int(src_data_rank)
            if src_idx < 0 or src_idx >= int(mesh_ranks.size):
                raise ValueError("src_data_rank must be a valid mesh-local rank")
            if mesh_ranks.size > 1:
                from jittor.distributed import broadcast
                local_tensor = jt.Var.copy(
                    broadcast(tensor, src=int(mesh_ranks[src_idx]), group=mesh.get_group())
                )
            else:
                local_tensor = jt.Var.copy(tensor)
        else:
            local_tensor = jt.Var.copy(tensor)
        return _mark_dtensor(local_tensor, mesh, placement_values, global_shape)
    if mesh.ndim != 1 or len(placement_values) != 1 or len(shard_placements) != 1:
        raise NotImplementedError("DTensor sharding currently supports one mesh axis")
    dim = shard_placements[0].dim
    if dim < 0:
        dim += len(global_shape)
    if dim < 0 or dim >= len(global_shape):
        raise IndexError("Shard dimension out of range")
    mesh_ranks = np.asarray(mesh.mesh).reshape(-1)
    rank_positions = np.flatnonzero(mesh_ranks == common._rank())
    if not rank_positions.size:
        raise RuntimeError("current rank is not a member of the DTensor mesh")
    world_size = int(mesh_ranks.size)
    local_rank = int(rank_positions[0])
    # PyTorch's ``src_data_rank=None`` means "the data is already replicated
    # on every rank, slice it locally". Context parallelism relies on that: the
    # caller broadcast the full sequence before sharding, and a second broadcast
    # here would overwrite a deliberately per-rank buffer with rank 0's copy.
    if src_data_rank is not None:
        src_idx = int(src_data_rank)
        if src_idx < 0 or src_idx >= world_size:
            raise ValueError("src_data_rank must be a valid mesh-local rank")
        if world_size > 1:
            from jittor.distributed import broadcast
            tensor = broadcast(tensor, src=int(mesh_ranks[src_idx]), group=mesh.get_group())
    dim_size = global_shape[dim]
    split_factor = int(getattr(shard_placements[0], "split_factor", 1))
    if split_factor > 1:
        parts = []
        for s0, e0 in _split_ranges(dim_size, split_factor):
            sub_ranges = _split_ranges(e0 - s0, world_size)
            rs, re = sub_ranges[local_rank]
            if re > rs:
                sl = [slice(None)] * len(global_shape)
                sl[dim] = slice(s0 + rs, s0 + re)
                parts.append(tensor[tuple(sl)])
        if parts:
            local_tensor = jt.Var.copy(
                jt.concat(parts, dim=dim) if len(parts) > 1 else parts[0]
            )
        else:
            sl = [slice(None)] * len(global_shape)
            sl[dim] = slice(0, 0)
            local_tensor = jt.Var.copy(tensor[tuple(sl)])
        return _mark_dtensor(local_tensor, mesh, placement_values, global_shape)
    if dim_size % world_size:
        raise NotImplementedError(
            "DTensor Shard requires an evenly divisible dimension")
    local_size = dim_size // world_size
    slices = [slice(None)] * len(global_shape)
    slices[dim] = slice(local_rank * local_size, (local_rank + 1) * local_size)
    local_tensor = jt.Var.copy(tensor[tuple(slices)])
    return _mark_dtensor(local_tensor, mesh, placement_values, global_shape)


def distribute_module(module, device_mesh=None, partition_fn=None, input_fn=None,
                      output_fn=None, **kwargs):
    if callable(partition_fn):
        partition_fn("", module, device_mesh)
    object.__setattr__(module, "_distribute_module_applied", True)
    object.__setattr__(module, "_dtensor_device_mesh", device_mesh)
    if callable(input_fn):
        object.__setattr__(module, "_dtensor_input_fn", input_fn)
    if callable(output_fn):
        object.__setattr__(module, "_dtensor_output_fn", output_fn)
    return module


def is_dtensor(obj):
    return isinstance(obj, DTensor) or hasattr(obj, "_dtensor_placements")


def _shape_from_args(args):
    if len(args) == 1 and isinstance(args[0], (tuple, list)):
        return tuple(int(x) for x in args[0])
    return tuple(int(x) for x in args)


def _np_dtype(dtype=None):
    if dtype is None:
        return np.float32
    name = getattr(dtype, "name", None) or _jittor_dtype_name(dtype).split(".")[-1]
    if name in ("float", "float32"):
        return np.float32
    if name in ("double", "float64"):
        return np.float64
    if name in ("half", "float16"):
        return np.float16
    if name in ("bfloat16",):
        return np.float32
    if name in ("long", "int64"):
        return np.int64
    if name in ("int", "int32"):
        return np.int32
    if name in ("bool", "bool_"):
        return np.bool_
    return np.float32


def _dtensor_from_array(array, device_mesh=None, placements=None, dtype=None):
    tensor = jt.array(array)
    if dtype is not None:
        try:
            tensor = tensor.astype(_jittor_dtype_name(dtype))
        except EXPECTED as exc:
            swallowed("fsdp2/dtensor.py _dtensor_from_array: tensor = tensor.astype(dtype)", exc)
            try:
                tensor = tensor.astype(_jittor_dtype_name(dtype).split(".")[-1])
            except EXPECTED as exc:
                swallowed("fsdp2/dtensor.py _dtensor_from_array: restore the saved dtype", exc,
                          "the DTensor keeps its source dtype, so a later op may promote "
                          "or truncate where torch would not")
    return _mark_dtensor(tensor, device_mesh, placements)


def empty(*size, device_mesh=None, placements=None, dtype=None, **kwargs):
    return _dtensor_from_array(
        np.empty(_shape_from_args(size), dtype=_np_dtype(dtype)),
        device_mesh, placements, dtype)


def ones(*size, device_mesh=None, placements=None, dtype=None, **kwargs):
    return _dtensor_from_array(
        np.ones(_shape_from_args(size), dtype=_np_dtype(dtype)),
        device_mesh, placements, dtype)


def zeros(*size, device_mesh=None, placements=None, dtype=None, **kwargs):
    return _dtensor_from_array(
        np.zeros(_shape_from_args(size), dtype=_np_dtype(dtype)),
        device_mesh, placements, dtype)


def full(size, fill_value, *, device_mesh=None, placements=None, dtype=None, **kwargs):
    return _dtensor_from_array(
        np.full(_shape_from_args((size,)), fill_value,
                dtype=_np_dtype(dtype)),
        device_mesh, placements, dtype)


def rand(*size, device_mesh=None, placements=None, dtype=None, **kwargs):
    return _dtensor_from_array(
        np.random.rand(*_shape_from_args(size)).astype(
            _np_dtype(dtype)),
        device_mesh, placements, dtype)


def randn(*size, device_mesh=None, placements=None, dtype=None, **kwargs):
    return _dtensor_from_array(
        np.random.randn(*_shape_from_args(size)).astype(
            _np_dtype(dtype)),
        device_mesh, placements, dtype)


def linspace(start, end, steps, *, device_mesh=None, placements=None, dtype=None, **kwargs):
    return _dtensor_from_array(
        np.linspace(start, end, int(steps), dtype=_np_dtype(dtype)),
        device_mesh, placements, dtype)


def logspace(start, end, steps, *, base=10.0, device_mesh=None, placements=None,
             dtype=None, **kwargs):
    return _dtensor_from_array(
        np.logspace(start, end, int(steps), base=base,
                    dtype=_np_dtype(dtype)),
        device_mesh, placements, dtype)


_EXPORTS = (
    "DeviceMesh",
    "init_device_mesh",
    "Placement",
    "Replicate",
    "Shard",
    "Partial",
    "_mark_dtensor",
    "_DTensorMeta",
    "DTensor",
    "distribute_tensor",
    "distribute_module",
    "is_dtensor",
    "_shape_from_args",
    "_np_dtype",
    "_dtensor_from_array",
    "empty",
    "ones",
    "zeros",
    "full",
    "rand",
    "randn",
    "linspace",
    "logspace",
)
