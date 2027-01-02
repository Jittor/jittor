"""DeviceMesh and DTensor compatibility types and factories."""
import operator
import types

import numpy as np

import jittor as jt
from jittor._core.dtypes import dtype_name as _jittor_dtype_name

from . import common
from ..diagnostics import EXPECTED, swallowed


def _torch_owner():
    from ..torch.tensor_state import compatibility_owner
    owner = compatibility_owner(jt)
    return owner if owner is not jt and hasattr(owner, "Tensor") else None


def _wrap_size(shape_tuple):
    shape_tuple = tuple(int(d) for d in shape_tuple)
    owner = _torch_owner()
    if owner is not None and hasattr(owner, "Size"):
        return owner.Size(shape_tuple)
    return shape_tuple


def _contiguous_strides(shape):
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = acc
        acc *= max(int(shape[idx]), 1)
    return tuple(strides)


def _as_local_tensor(tensor, *, copy=False):
    """Return a distinct local Tensor/Var preserving caller frontend type and requires_grad."""
    if getattr(type(tensor), "_is_dtensor_class", False):
        tensor = tensor._local_tensor
    if type(tensor) is jt.Var:
        orig_stop = tensor.is_stop_grad()
        out = jt.Var.copy(tensor) if copy else jt.Var.view(tensor, tuple(int(d) for d in tensor.shape))
        if orig_stop:
            jt.Var.stop_grad(out)
        else:
            jt.Var.start_grad(out)
        return out
    owner = _torch_owner()
    if owner is not None:
        from ..torch.frontend import tensor_frontend
        from ..torch.tensor_state import set_requires_grad_raw
        tensor_cls = owner.Tensor
        if not isinstance(tensor, jt.Var):
            with tensor_frontend(tensor_cls):
                return owner.as_tensor(tensor)
        orig_rg = bool(getattr(tensor, "requires_grad", False))
        if copy:
            det = tensor.detach() if hasattr(tensor, "detach") else tensor
            if hasattr(det, "clone"):
                out = det.clone()
            else:
                from jittor._core.var import device_scope_like
                with jt.no_grad(), device_scope_like(det, prefer_reference=True), tensor_frontend(tensor_cls, like=det):
                    out = jt.Var.copy(det)
            jt.Var.stop_grad(out)
            set_requires_grad_raw(jt, out, orig_rg)
            return out
        if not orig_rg and hasattr(tensor, "detach"):
            return tensor.detach()
        return tensor.view_as(tensor)
    if not isinstance(tensor, jt.Var):
        return jt.array(tensor)
    return jt.Var.copy(tensor) if copy else jt.Var.view(tensor, tuple(int(d) for d in tensor.shape))


def _implicit_replication_enabled():
    from . import public_helpers
    return bool(getattr(public_helpers._IMPLICIT_REPLICATION_STATE, "enabled", False))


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
        self._flatten_meshes = {}
        self._flatten_axes = {}
        self._init_backend = bool(_init_backend)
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

    @staticmethod
    def _expand_axes(axes):
        expanded = []
        for axis in axes:
            if isinstance(axis, (tuple, list)):
                expanded.extend(int(a) for a in axis)
            else:
                expanded.append(int(axis))
        return tuple(expanded)

    def _flattened_lookup(self, name):
        root = self._root
        flattened = getattr(root, "_flatten_meshes", {}).get(name)
        if flattened is None:
            return None, None
        flat_axes = getattr(root, "_flatten_axes", {}).get(name)
        if flat_axes is not None and not set(flat_axes).issubset(
                self._expand_axes(self._root_axes)):
            return None, None
        return flattened, flat_axes

    def __getitem__(self, key):
        keys = key if isinstance(key, (tuple, list)) else (key,)
        if len(keys) == 1 and isinstance(keys[0], str):
            flattened, _ = self._flattened_lookup(keys[0])
            if flattened is not None:
                return flattened
        axis_specs = []
        shape = []
        names = []
        for k in keys:
            if isinstance(k, str) and (
                    self.mesh_dim_names is None or k not in self.mesh_dim_names):
                flattened, flat_axes = self._flattened_lookup(k)
                if flattened is not None and flat_axes is not None:
                    axis_specs.append(flat_axes)
                    shape.append(common._prod(self._root.shape[a] for a in flat_axes))
                    names.append(k)
                    continue
            d = self._dim(k)
            axis_specs.append(self._root_axes[d])
            shape.append(self.shape[d])
            names.append(self.mesh_dim_names[d] if self.mesh_dim_names is not None else None)
        expanded_axes = self._expand_axes(axis_specs)
        if not axis_specs or len(set(expanded_axes)) != len(expanded_axes):
            raise ValueError("mesh selection needs distinct dimensions")
        groups = self._axis_groups(expanded_axes)
        rank = common._rank()
        selected = next((ranks for ranks, _ in groups if rank in ranks), None)
        if selected is None:
            raise RuntimeError("current rank is not a member of this mesh")
        result = object.__new__(DeviceMesh)
        result.device_type = self.device_type
        result.shape = tuple(shape)
        result.ndim = len(shape)
        result.mesh = np.asarray(selected, dtype=np.int64).reshape(result.shape)
        result.mesh.setflags(write=False)
        result.mesh_dim_names = (
            tuple(names) if all(name is not None for name in names) else None)
        result._root = self._root
        result._root_axes = tuple(axis_specs)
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
        if isinstance(mesh_dim, str) and (
                self.mesh_dim_names is None or mesh_dim not in self.mesh_dim_names):
            flattened, _ = self._flattened_lookup(mesh_dim)
            if flattened is not None:
                return flattened.get_group()
        axis = self._root_axes[self._dim(mesh_dim)]
        axes = tuple(axis) if isinstance(axis, (tuple, list)) else (axis,)
        for ranks, group in self._axis_groups(axes):
            if common._rank() in ranks:
                return group
        raise RuntimeError("current rank is not a member of this mesh")

    def get_all_groups(self):
        return [self.get_group(dim) for dim in range(self.ndim)]

    def get_coordinate(self):
        coordinates = np.argwhere(self.mesh == common._rank())
        return coordinates[0].tolist() if len(coordinates) else None

    def _flatten(self, mesh_dim_name=None):
        flat_axes = self._expand_axes(self._root_axes)
        groups = self._axis_groups(flat_axes)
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
            flattened_axes = getattr(root, "_flatten_axes", None)
            if flattened_axes is None:
                flattened_axes = root._flatten_axes = {}
            flattened_axes[mesh_dim_name] = flat_axes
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
    def is_shard(self, dim=None):
        if not isinstance(self, Shard):
            return False
        return True if dim is None else self.dim == int(dim)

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
        return "Partial(%s)" % (self.reduce_op,)


def _full_tensor(dtensor, *args, **kwargs):
    """Reassemble a DTensor's global value by redistributing to Replicate."""
    local = getattr(dtensor, "_local_tensor", dtensor)
    mesh = getattr(dtensor, "device_mesh", None) or getattr(dtensor, "_dtensor_device_mesh", None)
    placements = tuple(getattr(dtensor, "placements", None)
                       or getattr(dtensor, "_dtensor_placements", None)
                       or (Replicate(),))
    mesh_size = int(np.asarray(mesh.mesh).size) if mesh is not None else common._world_size()
    if mesh_size <= 1 and common._world_size() <= 1:
        return _as_local_tensor(local)
    if all(p.is_replicate() for p in placements):
        return _as_local_tensor(local)
    target_pls = tuple(Replicate() for _ in range(mesh.ndim if mesh is not None else len(placements)))
    replicated = _redistribute_dtensor(dtensor, device_mesh=mesh, placements=target_pls)
    return replicated.to_local()


class _DTensorSizeMethod:
    """Expose global DTensor dimensions while storage keeps its local shape."""

    def __init__(self, shape):
        self.shape = tuple(int(dim) for dim in shape)

    def __call__(self, dim=None):
        if dim is None:
            return _wrap_size(self.shape)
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
    comm_local = local
    if (getattr(comm_local, "placement_backend", None) == 0
            and world_size > 1
            and group._get_backend_name() in ("nccl", "hccl")):
        with jt.no_grad():
            comm_local = comm_local.detach().cuda(jt.current_device())
    with jt.no_grad(), device_scope_like(comm_local, prefer_reference=True):
        local_ndim_var = jt.array([len(local_shape)], dtype="int64").stop_grad()
        gathered_ndims = _dist.all_gather(local_ndim_var, group=group)
    actual_ndims = [int(v) for v in gathered_ndims.detach().numpy().reshape(-1)]
    if len(actual_ndims) != world_size or any(nd != expected_ndim for nd in actual_ndims):
        raise ValueError(
            f"DTensor local ranks {actual_ndims} do not match global shape {global_shape}"
        )
    with jt.no_grad(), device_scope_like(comm_local, prefer_reference=True):
        local_shape_var = jt.array(list(local_shape), dtype="int64").unsqueeze(0).stop_grad()
        gathered_shapes = _dist.all_gather(local_shape_var, group=group)
    all_shapes = [
        tuple(int(v) for v in row)
        for row in gathered_shapes.detach().numpy().reshape((world_size, expected_ndim))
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
    orig_rg = bool(getattr(local, "requires_grad", False))
    local_det = comm_local.detach() if hasattr(comm_local, "detach") else comm_local
    max_len = max(rank_lengths) if rank_lengths else 0
    with jt.no_grad():
        if cur_len < max_len:
            pad_shape = list(local_det.shape)
            pad_shape[dim] = max_len - cur_len
            with device_scope_like(local_det, prefer_reference=True):
                pad = jt.zeros(pad_shape, dtype=local_det.dtype).stop_grad()
                padded = jt.concat([local_det, pad], dim=dim).stop_grad()
        else:
            padded = local_det
        gathered = _dist.all_gather(padded.unsqueeze(0).stop_grad(), group=group)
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
        res = jt.Var.copy(local_det[tuple(sl)])
    else:
        res = jt.concat(ordered, dim=dim) if len(ordered) > 1 else jt.Var.copy(ordered[0])
    if comm_local is not local:
        res = res.cpu()
    return _wrap_distributed_local(res, _torch_owner() is not None and isinstance(local, _torch_owner().Tensor), orig_rg, ref_var=local)


def _all_reduce_partial_to_full(local, mesh, placement):
    from jittor import distributed as _dist
    if not _dist.is_initialized():
        raise NotImplementedError(
            "DTensor.redistribute across multiple ranks requires an initialized process group"
        )
    op = str(getattr(placement, "reduce_op", "sum")).lower()
    if op not in ("sum", "avg", "mean", "min", "max"):
        raise NotImplementedError(f"DTensor Partial({op!r}) reduction is not supported")
    reduce_name = "mean" if op == "avg" else op
    orig_rg = bool(getattr(local, "requires_grad", False))
    owner = _torch_owner()
    with jt.no_grad():
        det = local.detach() if hasattr(local, "detach") else local
        out = jt.Var.copy(det)
        jt.Var.stop_grad(out)
        reduced = _dist.all_reduce(out, op=reduce_name, group=mesh.get_group())
    if owner is not None and isinstance(local, owner.Tensor):
        from ..torch.frontend import tensor_frontend
        from ..torch.tensor_state import set_requires_grad_raw
        with jt.no_grad(), tensor_frontend(owner.Tensor, like=local):
            res = jt.Var.copy(reduced)
        jt.Var.stop_grad(res)
        set_requires_grad_raw(jt, res, orig_rg)
        return res
    if orig_rg:
        jt.Var.start_grad(reduced)
    else:
        jt.Var.stop_grad(reduced)
    return reduced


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
        return _build_dtensor(local, dst_mesh, dst_pls, global_shape=src_global_shape, copy=True)
    if not same_mesh or dst_mesh is None or dst_mesh.ndim != 1 or len(src_pls) != 1 or len(dst_pls) != 1:
        raise NotImplementedError(
            "DTensor.redistribute currently supports single-axis redistribution on the same mesh"
        )
    if any(isinstance(p, Partial) for p in dst_pls):
        raise NotImplementedError("DTensor.redistribute does not support target Partial placements")

    world_size = int(np.asarray(dst_mesh.mesh).size)
    if world_size <= 1:
        return _build_dtensor(local, dst_mesh, dst_pls, global_shape=src_global_shape, copy=True)

    src_p = src_pls[0]
    dst_p = dst_pls[0]
    if isinstance(src_p, Replicate):
        full = local
    elif isinstance(src_p, Shard):
        full = _all_gather_shard_to_full(
            local, src_mesh, src_p, src_global_shape, shape_inferred=shape_inferred
        )
    elif isinstance(src_p, Partial):
        full = _all_reduce_partial_to_full(local, src_mesh, src_p)
    else:
        raise NotImplementedError(f"DTensor.redistribute does not support source placement {src_p!r}")

    if isinstance(dst_p, Replicate):
        return _build_dtensor(full, dst_mesh, dst_pls, global_shape=src_global_shape, copy=True)
    if isinstance(dst_p, Shard):
        return distribute_tensor(full, dst_mesh, dst_pls, src_data_rank=None)
    raise NotImplementedError(f"DTensor.redistribute does not support target placement {dst_p!r}")


def _build_dtensor(local_tensor, device_mesh=None, placements=None, global_shape=None,
                   global_stride=None, *, copy=False):
    local = _as_local_tensor(local_tensor, copy=copy)
    return DTensor(
        local,
        device_mesh=device_mesh,
        placements=placements,
        _global_shape=global_shape,
        _global_stride=global_stride,
    )


def _mark_dtensor(tensor, device_mesh=None, placements=None, global_shape=None):
    return _build_dtensor(tensor, device_mesh, placements, global_shape=global_shape, copy=False)


_DTensorMetaBase = jt.core._tensor_meta_base() if hasattr(jt.core, "_tensor_meta_base") else type


def _is_plain_tensor_operand(obj):
    if getattr(type(obj), "_is_dtensor_class", False) or hasattr(obj, "_dtensor_placements"):
        return False
    if isinstance(obj, jt.Var):
        return True
    owner = _torch_owner()
    return owner is not None and isinstance(obj, owner.Tensor)


def _check_no_mixed_tensor_and_dtensor(aten_name, args, kwargs=None):
    if _implicit_replication_enabled():
        return
    def _scan(item):
        if _is_plain_tensor_operand(item):
            raise RuntimeError(
                f"aten.{aten_name} got mixed torch.Tensor and DTensor, need to convert all "
                "torch.Tensor to DTensor before calling distributed operators!"
            )
        if isinstance(item, (list, tuple)):
            for sub in item:
                _scan(sub)
    for a in args:
        _scan(a)
    if kwargs:
        for v in kwargs.values():
            _scan(v)


def _normalize_dim(dim, ndim):
    d = int(dim)
    if d < 0:
        d += ndim
    if d < 0 or d >= ndim:
        raise IndexError("Dimension out of range")
    return d


class _DTensorMeta(_DTensorMetaBase):
    def __instancecheck__(cls, obj):
        return type.__instancecheck__(cls, obj) or hasattr(obj, "_dtensor_placements")


class DTensor(jt.Var, metaclass=_DTensorMeta):
    _frontend_backend = jt
    _is_dtensor_class = True

    def __new__(cls, local_tensor, device_mesh=None, placements=None, **kwargs):
        from jittor._core.var import device_scope_like
        ref = local_tensor._local_tensor if getattr(type(local_tensor), "_is_dtensor_class", False) else local_tensor
        token = jt.core._set_tensor_frontend_type(cls)
        try:
            if isinstance(ref, jt.Var):
                if bool(getattr(ref, "_is_meta", False)):
                    obj = jt.core.meta_empty([0], "float32")
                else:
                    with device_scope_like(ref, prefer_reference=True):
                        obj = jt.empty((0,), dtype="float32")
            else:
                obj = jt.empty((0,), dtype="float32")
        finally:
            jt.core._reset_tensor_frontend_type(token)
        jt.Var.stop_grad(obj)
        return obj

    def __init__(self, local_tensor, device_mesh=None, placements=None, **kwargs):
        global_shape = kwargs.pop("_global_shape", kwargs.pop("shape", None))
        global_stride = kwargs.pop("_global_stride", kwargs.pop("stride", None))
        local = _as_local_tensor(local_tensor, copy=False)
        mesh = device_mesh or DeviceMesh(
            "cuda" if getattr(jt, "has_cuda", 0) else "cpu", (0,))
        pls = tuple(placements or (Replicate(),))
        shape_inferred = global_shape is None
        resolved_shape = (
            _infer_global_shape(local.shape, mesh, pls)
            if shape_inferred
            else tuple(int(dim) for dim in global_shape)
        )
        resolved_stride = (
            _contiguous_strides(resolved_shape)
            if global_stride is None
            else tuple(int(s) for s in global_stride)
        )
        from .compat_types import DTensorSpec
        object.__setattr__(self, "_local_tensor", local)
        object.__setattr__(self, "device_mesh", mesh)
        object.__setattr__(self, "placements", pls)
        object.__setattr__(self, "_dtensor_device_mesh", mesh)
        object.__setattr__(self, "_dtensor_placements", pls)
        object.__setattr__(self, "_dtensor_global_shape", resolved_shape)
        object.__setattr__(self, "_dtensor_global_stride", resolved_stride)
        object.__setattr__(self, "_dtensor_shape_inferred", shape_inferred)
        object.__setattr__(self, "_spec", DTensorSpec(mesh=mesh, placements=pls))
        if bool(getattr(local, "requires_grad", False)):
            jt.Var.start_grad(self)

    @staticmethod
    def from_local(local_tensor, device_mesh=None, placements=None, run_check=False,
                   shape=None, stride=None, grad_placements=None, **kwargs):
        return _build_dtensor(
            local_tensor, device_mesh, placements,
            global_shape=shape, global_stride=stride, copy=False,
        )

    @property
    def grad(self):
        entry = vars(self).get("_jittor_fsdp2_entry")
        if entry is None:
            return getattr(self._local_tensor, "grad", None)
        raw = getattr(entry.shard, "_torch_grad", None)
        if raw is None:
            return None
        local = raw[:common._prod(entry.local_shape)].reshape(entry.local_shape)
        grad = DTensor(local, self.device_mesh, self.placements, shape=self.shape)
        object.__setattr__(grad, "_fsdp_local_grad", raw)
        return grad

    @grad.setter
    def grad(self, value):
        entry = vars(self).get("_jittor_fsdp2_entry")
        if entry is None:
            self._local_tensor.grad = value
            return
        if getattr(type(value), "_is_dtensor_class", False):
            value = common._pad_flat(value.to_local().reshape((-1,)), entry.shard_numel)
        object.__setattr__(entry.shard, "_torch_grad", value)
        object.__setattr__(self, "_torch_grad", value)

    def __float__(self):
        return float(self.full_tensor())

    def to_local(self, *, grad_placements=None, **kwargs):
        return _as_local_tensor(self._local_tensor, copy=False)

    def full_tensor(self, *, grad_placements=None, **kwargs):
        return _full_tensor(self, grad_placements=grad_placements, **kwargs)

    def redistribute(self, device_mesh=None, placements=None, *, async_op=False, **kwargs):
        return _redistribute_dtensor(self, device_mesh=device_mesh, placements=placements)

    @property
    def shape(self):
        return _wrap_size(self._dtensor_global_shape)

    def size(self, dim=None):
        if dim is None:
            return _wrap_size(self._dtensor_global_shape)
        d = _normalize_dim(dim, len(self._dtensor_global_shape))
        return self._dtensor_global_shape[d]

    def stride(self, dim=None):
        if dim is None:
            return self._dtensor_global_stride
        d = _normalize_dim(dim, len(self._dtensor_global_stride))
        return self._dtensor_global_stride[d]

    @property
    def ndim(self):
        return len(self._dtensor_global_shape)

    def dim(self):
        return len(self._dtensor_global_shape)

    def numel(self):
        return int(common._prod(self._dtensor_global_shape))

    def nelement(self):
        return self.numel()

    def element_size(self):
        return int(self._local_tensor.element_size())

    @property
    def nbytes(self):
        return self.numel() * self.element_size()

    def data_ptr(self):
        return int(self._local_tensor.data_ptr())

    def storage_offset(self):
        return int(self._local_tensor.storage_offset())

    def untyped_storage(self):
        return self._local_tensor.untyped_storage()

    def storage(self):
        return self._local_tensor.storage()

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if len(shape) == 1 and not isinstance(shape[0], (int, np.integer)):
            old_esize = self.element_size()
            viewed = self._local_tensor.view(shape[0])
            new_esize = int(viewed.element_size())
            old_gshape = tuple(int(d) for d in self._dtensor_global_shape)
            if len(old_gshape) == 0:
                if new_esize != old_esize:
                    raise RuntimeError("self.size(-1) must be divisible by new element size")
                new_gshape = ()
            else:
                last_bytes = old_gshape[-1] * old_esize
                if last_bytes % new_esize != 0:
                    raise RuntimeError("self.size(-1) must be divisible by new element size")
                new_gshape = old_gshape[:-1] + (last_bytes // new_esize,)
            return _build_dtensor(viewed, self.device_mesh, self.placements, global_shape=new_gshape)

        target = tuple(int(d) for d in shape)
        neg = [i for i, d in enumerate(target) if d == -1]
        if len(neg) > 1:
            raise RuntimeError("only one dimension can be inferred")
        total_numel = self.numel()
        if len(neg) == 1:
            known = common._prod([d for d in target if d != -1])
            if known <= 0 or total_numel % known != 0:
                raise RuntimeError(f"shape '{list(target)}' is invalid for input of size {total_numel}")
            idx = neg[0]
            target = target[:idx] + (total_numel // known,) + target[idx + 1:]
        if common._prod(target) != total_numel:
            raise RuntimeError(f"shape '{list(target)}' is invalid for input of size {total_numel}")

        old_gshape = tuple(int(d) for d in self._dtensor_global_shape)
        old_lshape = tuple(int(d) for d in self._local_tensor.shape)
        mesh_arr = np.asarray(self.device_mesh.mesh)

        def _remap_shard(p, new_dim):
            if isinstance(p, _StridedShard):
                return _StridedShard(new_dim, split_factor=p.split_factor)
            return Shard(new_dim)

        active_shards = []
        for mesh_dim, p in enumerate(self.placements):
            if isinstance(p, Shard) and mesh_dim < mesh_arr.ndim and int(mesh_arr.shape[mesh_dim]) > 1:
                active_shards.append((mesh_dim, _normalize_dim(p.dim, len(old_gshape)), p))

        if not active_shards:
            new_placements = []
            for p in self.placements:
                if isinstance(p, Shard):
                    if len(target) == 0:
                        new_placements.append(Replicate())
                    else:
                        d = _normalize_dim(p.dim, len(old_gshape)) if old_gshape else 0
                        new_placements.append(_remap_shard(p, d if d < len(target) else 0))
                else:
                    new_placements.append(p)
            viewed = self._local_tensor.view(*target)
            return _build_dtensor(viewed, self.device_mesh, tuple(new_placements), global_shape=target)

        if len(target) == 1:
            unique_axes = {axis for _, axis, _ in active_shards}
            if len(unique_axes) == 1:
                sharded_axis = next(iter(unique_axes))
                if common._prod(old_gshape[:sharded_axis]) == 1:
                    new_placements = tuple(
                        _remap_shard(p, 0) if isinstance(p, Shard) else p
                        for p in self.placements
                    )
                    viewed = self._local_tensor.view(-1)
                    return _build_dtensor(
                        viewed, self.device_mesh, new_placements, global_shape=target
                    )
            raise NotImplementedError(
                "flattening a multi-rank DTensor sharded on a non-outermost or multiple dimensions is not supported"
            )

        # General multi-rank sharded reshape: every actively sharded axis must
        # map unambiguously to a target axis with the exact same global extent
        # and prefix product so sharded dimensions are neither split nor merged.
        old_prefixes = []
        acc = 1
        for d in old_gshape:
            old_prefixes.append(acc)
            acc *= d
        target_prefixes = []
        acc = 1
        for d in target:
            target_prefixes.append(acc)
            acc *= d

        axis_map = {}
        used_targets = set()
        for _, axis, _ in active_shards:
            if axis in axis_map:
                continue
            candidates = [
                ti for ti, tdim in enumerate(target)
                if ti not in used_targets
                and tdim == old_gshape[axis]
                and target_prefixes[ti] == old_prefixes[axis]
            ]
            if not candidates:
                raise NotImplementedError(
                    f"DTensor.view cannot reshape {old_gshape} to {target} across sharded dim {axis}"
                )
            chosen = candidates[0]
            axis_map[axis] = chosen
            used_targets.add(chosen)

        local_shape = list(target)
        for old_axis, new_axis in axis_map.items():
            local_shape[new_axis] = old_lshape[old_axis]
        if common._prod(local_shape) != int(self._local_tensor.numel()):
            raise NotImplementedError(
                f"DTensor.view cannot map local shape {old_lshape} to {tuple(local_shape)}"
            )
        new_placements = []
        for mesh_dim, p in enumerate(self.placements):
            if isinstance(p, Shard):
                old_axis = _normalize_dim(p.dim, len(old_gshape)) if old_gshape else 0
                if old_axis in axis_map:
                    new_placements.append(_remap_shard(p, axis_map[old_axis]))
                else:
                    new_placements.append(
                        _remap_shard(p, old_axis if old_axis < len(target) else 0)
                        if len(target) > 0 else Replicate()
                    )
            else:
                new_placements.append(p)
        viewed = self._local_tensor.view(*local_shape)
        return _build_dtensor(viewed, self.device_mesh, tuple(new_placements), global_shape=target)

    def __getitem__(self, key):
        local = self._local_tensor
        mesh_arr = np.asarray(self.device_mesh.mesh)
        active_sharded_dims = {
            _normalize_dim(p.dim, self.ndim)
            for mesh_dim, p in enumerate(self.placements)
            if isinstance(p, Shard) and mesh_dim < mesh_arr.ndim and int(mesh_arr.shape[mesh_dim]) > 1
        }

        if not active_sharded_dims:
            sliced = local[key]
            if not isinstance(sliced, jt.Var):
                return sliced
            gshape = tuple(int(d) for d in sliced.shape)
            new_placements = tuple(
                Replicate()
                if isinstance(p, Shard)
                and (len(gshape) == 0 or p.dim >= len(gshape) or p.dim < -len(gshape))
                else p
                for p in self.placements
            )
            return _build_dtensor(sliced, self.device_mesh, new_placements, global_shape=gshape)

        # 1D end-element query (`tensor.view(-1)[-1]`) used by safetensors to
        # compute the local storage end address `data_ptr() + element_size()`.
        scalar_key = key[0] if isinstance(key, tuple) and len(key) == 1 else key
        if self.ndim == 1 and isinstance(scalar_key, (int, np.integer)) and not isinstance(scalar_key, bool):
            idx = int(scalar_key)
            gsize = int(self._dtensor_global_shape[0])
            if gsize == 0 or idx < -gsize or idx >= gsize:
                raise IndexError(f"index {idx} is out of bounds for dimension 0 with size {gsize}")
            if idx == -1:
                lsize = int(local.numel())
                if lsize == 0:
                    return _build_dtensor(
                        local,
                        self.device_mesh,
                        tuple(Replicate() for _ in self.placements),
                        global_shape=(),
                    )
                elem = local[-1]
                return _build_dtensor(
                    elem,
                    self.device_mesh,
                    tuple(Replicate() for _ in self.placements),
                    global_shape=(),
                )
            raise NotImplementedError("indexing along a sharded DTensor dimension is not supported")

        items = key if isinstance(key, tuple) else (key,)
        ellipsis_positions = [i for i, item in enumerate(items) if item is Ellipsis]
        if len(ellipsis_positions) > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if ellipsis_positions:
            epos = ellipsis_positions[0]
            non_none = sum(1 for item in items if item is not None and item is not Ellipsis)
            if non_none > self.ndim:
                raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
            fill = (slice(None),) * (self.ndim - non_none)
            items = items[:epos] + fill + items[epos + 1:]

        consumed_dims = sum(1 for item in items if item is not None)
        if consumed_dims > self.ndim:
            raise IndexError(f"too many indices for tensor of dimension {self.ndim}")
        if consumed_dims < self.ndim:
            items = items + (slice(None),) * (self.ndim - consumed_dims)

        old_gshape = tuple(int(d) for d in self._dtensor_global_shape)
        axis_map = {}
        new_gshape = []
        old_dim = 0
        new_dim = 0
        for item in items:
            if item is None:
                new_gshape.append(1)
                new_dim += 1
                continue
            if old_dim in active_sharded_dims:
                is_full_slice = (
                    isinstance(item, slice)
                    and item.start is None
                    and item.stop is None
                    and (item.step is None or item.step == 1)
                )
                if not is_full_slice:
                    raise NotImplementedError(
                        f"indexing along sharded DTensor dimension {old_dim} is not supported"
                    )
                axis_map[old_dim] = new_dim
                new_gshape.append(old_gshape[old_dim])
                old_dim += 1
                new_dim += 1
                continue
            if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                idx = int(item)
                dim_size = old_gshape[old_dim]
                if idx < -dim_size or idx >= dim_size:
                    raise IndexError(
                        f"index {idx} is out of bounds for dimension {old_dim} with size {dim_size}"
                    )
                axis_map[old_dim] = None
                old_dim += 1
                continue
            if isinstance(item, slice):
                axis_map[old_dim] = new_dim
                new_gshape.append(len(range(*item.indices(old_gshape[old_dim]))))
                old_dim += 1
                new_dim += 1
                continue
            raise NotImplementedError("unsupported index type for sharded DTensor")

        def _remap_shard(p, dim):
            if isinstance(p, _StridedShard):
                return _StridedShard(dim, split_factor=p.split_factor)
            return Shard(dim)

        new_placements = []
        for mesh_dim, p in enumerate(self.placements):
            if isinstance(p, Shard):
                d = _normalize_dim(p.dim, self.ndim)
                mapped = axis_map.get(d)
                if mapped is None:
                    new_placements.append(Replicate())
                else:
                    new_placements.append(_remap_shard(p, mapped))
            else:
                new_placements.append(p)

        sliced = local[key]
        if not isinstance(sliced, jt.Var):
            return sliced
        return _build_dtensor(
            sliced, self.device_mesh, tuple(new_placements), global_shape=tuple(new_gshape)
        )

    @property
    def dtype(self):
        return self._local_tensor.dtype

    @property
    def device(self):
        return self._local_tensor.device

    @property
    def layout(self):
        return getattr(self._local_tensor, "layout", None)

    @property
    def is_cuda(self):
        return bool(getattr(self._local_tensor, "is_cuda", False))

    @property
    def is_cpu(self):
        return bool(getattr(self._local_tensor, "is_cpu", not self.is_cuda))

    @property
    def is_meta(self):
        return bool(getattr(self._local_tensor, "is_meta", False))

    @property
    def requires_grad(self):
        return bool(self._local_tensor.requires_grad)

    @requires_grad.setter
    def requires_grad(self, value):
        self.requires_grad_(bool(value))

    def requires_grad_(self, requires_grad=True):
        flag = bool(requires_grad)
        entry = vars(self).get("_jittor_fsdp2_entry")
        if entry is not None:
            entry.shard.requires_grad_(flag)
            self._local_tensor._set_requires_grad_mirrored(flag)
        elif hasattr(self._local_tensor, "requires_grad_"):
            self._local_tensor.requires_grad_(flag)
        elif flag:
            self._local_tensor.start_grad()
        else:
            self._local_tensor.stop_grad()
        if flag:
            jt.Var.start_grad(self)
        else:
            jt.Var.stop_grad(self)
        return self

    def detach(self):
        local_det = self._local_tensor.detach()
        out = DTensor(
            local_det,
            device_mesh=self.device_mesh,
            placements=self.placements,
            _global_shape=None if self._dtensor_shape_inferred else self._dtensor_global_shape,
            _global_stride=self._dtensor_global_stride,
        )
        out.requires_grad_(False)
        return out

    def clone(self, *, memory_format=None):
        local_c = (
            self._local_tensor.clone(memory_format=memory_format)
            if memory_format is not None and hasattr(self._local_tensor, "clone")
            else jt.Var.copy(self._local_tensor)
        )
        return _build_dtensor(
            local_c, self.device_mesh, self.placements,
            global_shape=None if self._dtensor_shape_inferred else self._dtensor_global_shape,
        )

    def contiguous(self, memory_format=None):
        local_c = self._local_tensor.contiguous() if hasattr(self._local_tensor, "contiguous") else self._local_tensor
        return _build_dtensor(
            local_c, self.device_mesh, self.placements,
            global_shape=None if self._dtensor_shape_inferred else self._dtensor_global_shape,
        )

    def _wrap_local_like(self, local):
        if local is self._local_tensor:
            return self
        return _build_dtensor(
            local, self.device_mesh, self.placements,
            global_shape=None if self._dtensor_shape_inferred else self._dtensor_global_shape,
            global_stride=self._dtensor_global_stride,
        )

    def location(self):
        return self._local_tensor.location()

    def to(self, *args, **kwargs):
        return self._wrap_local_like(self._local_tensor.to(*args, **kwargs))

    def cast(self, dtype):
        return self._wrap_local_like(self._local_tensor.cast(dtype))

    def type(self, dtype=None, non_blocking=False, **kwargs):
        if dtype is None:
            return self._local_tensor.type()
        return self._wrap_local_like(
            self._local_tensor.type(dtype, non_blocking=non_blocking, **kwargs)
        )

    def cpu(self):
        return self.to("cpu")

    def cuda(self, device=None, non_blocking=False):
        target = "cuda" if device is None else device
        return self.to(target)

    def float(self):
        return self._wrap_local_like(self._local_tensor.float())

    def double(self):
        return self._wrap_local_like(self._local_tensor.double())

    def half(self):
        return self._wrap_local_like(self._local_tensor.half())

    def bfloat16(self):
        return self._wrap_local_like(self._local_tensor.bfloat16())

    def permute(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        ndim = self.ndim
        perm = tuple(_normalize_dim(d, ndim) for d in dims)
        if len(perm) != ndim or len(set(perm)) != ndim:
            raise RuntimeError(f"permute: invalid permutation {dims} for ndim {ndim}")
        new_local = self._local_tensor.permute(*perm)
        new_global_shape = tuple(self._dtensor_global_shape[d] for d in perm)
        new_global_stride = tuple(self._dtensor_global_stride[d] for d in perm)
        new_pls = []
        for p in self.placements:
            if isinstance(p, _StridedShard):
                sd = _normalize_dim(p.dim, ndim)
                new_pls.append(_StridedShard(perm.index(sd), split_factor=p.split_factor))
            elif isinstance(p, Shard):
                sd = _normalize_dim(p.dim, ndim)
                new_pls.append(Shard(perm.index(sd)))
            else:
                new_pls.append(p)
        return _build_dtensor(
            new_local, self.device_mesh, tuple(new_pls),
            global_shape=None if self._dtensor_shape_inferred else new_global_shape,
            global_stride=new_global_stride,
        )

    def transpose(self, dim0, dim1):
        ndim = self.ndim
        d0 = _normalize_dim(dim0, ndim)
        d1 = _normalize_dim(dim1, ndim)
        perm = list(range(ndim))
        perm[d0], perm[d1] = perm[d1], perm[d0]
        return self.permute(*perm)

    def t(self):
        if self.ndim > 2:
            raise RuntimeError(f"t() expects a tensor with <= 2 dimensions, but self is {self.ndim}D")
        if self.ndim < 2:
            return self
        return self.transpose(0, 1)

    @property
    def T(self):
        if self.ndim < 2:
            return self
        return self.permute(*reversed(range(self.ndim)))

    def sum(self, dim=None, keepdim=False, *, dtype=None):
        kw = {} if dtype is None else {"dtype": dtype}
        ndim = self.ndim
        if dim is None:
            local_out = self._local_tensor.sum(**kw)
            new_shape = ()
            new_pls = tuple(
                Partial("sum") if isinstance(p, Shard) else p
                for p in self.placements
            )
            return _build_dtensor(local_out, self.device_mesh, new_pls, global_shape=new_shape)
        dims = (dim,) if isinstance(dim, int) else tuple(dim)
        norm_dims = sorted({_normalize_dim(d, ndim) for d in dims})
        local_out = self._local_tensor.sum(dim=dim, keepdim=keepdim, **kw)
        if keepdim:
            new_shape = tuple(
                1 if idx in norm_dims else s
                for idx, s in enumerate(self._dtensor_global_shape)
            )
        else:
            new_shape = tuple(
                s for idx, s in enumerate(self._dtensor_global_shape)
                if idx not in norm_dims
            )
        new_pls = []
        for p in self.placements:
            if isinstance(p, Shard):
                sd = _normalize_dim(p.dim, ndim)
                if sd in norm_dims:
                    new_pls.append(Partial("sum"))
                else:
                    shift = 0 if keepdim else sum(1 for rd in norm_dims if rd < sd)
                    new_pls.append(Shard(sd - shift))
            else:
                new_pls.append(p)
        return _build_dtensor(local_out, self.device_mesh, tuple(new_pls), global_shape=new_shape)

    def _elementwise_binary(self, other, aten_name, py_op, reflected=False):
        _check_no_mixed_tensor_and_dtensor(aten_name, (other,))
        if isinstance(other, DTensor):
            rhs_dt = other
            if rhs_dt.placements != self.placements:
                rhs_dt = rhs_dt.redistribute(self.device_mesh, self.placements)
            lhs_local = rhs_dt._local_tensor if reflected else self._local_tensor
            rhs_local = self._local_tensor if reflected else rhs_dt._local_tensor
            out_local = py_op(lhs_local, rhs_local)
            out_shape = np.broadcast_shapes(self._dtensor_global_shape, rhs_dt._dtensor_global_shape)
            return _build_dtensor(out_local, self.device_mesh, self.placements, global_shape=out_shape)
        lhs_local = other if reflected else self._local_tensor
        rhs_local = self._local_tensor if reflected else other
        out_local = py_op(lhs_local, rhs_local)
        return _build_dtensor(
            out_local, self.device_mesh, self.placements,
            global_shape=None if self._dtensor_shape_inferred else self._dtensor_global_shape,
        )

    def __add__(self, other):
        return self._elementwise_binary(other, "add.Tensor", operator.add, False)

    def __radd__(self, other):
        return self._elementwise_binary(other, "add.Tensor", operator.add, True)

    def __sub__(self, other):
        return self._elementwise_binary(other, "sub.Tensor", operator.sub, False)

    def __rsub__(self, other):
        return self._elementwise_binary(other, "sub.Tensor", operator.sub, True)

    def __mul__(self, other):
        return self._elementwise_binary(other, "mul.Tensor", operator.mul, False)

    def __rmul__(self, other):
        return self._elementwise_binary(other, "mul.Tensor", operator.mul, True)

    def __truediv__(self, other):
        return self._elementwise_binary(other, "div.Tensor", operator.truediv, False)

    def __rtruediv__(self, other):
        return self._elementwise_binary(other, "div.Tensor", operator.truediv, True)

    def __neg__(self):
        return _build_dtensor(-self._local_tensor, self.device_mesh, self.placements,
                              global_shape=self._dtensor_global_shape)

    def __abs__(self):
        return _build_dtensor(abs(self._local_tensor), self.device_mesh, self.placements,
                              global_shape=self._dtensor_global_shape)

    def _jt_op_dispatch(self, op_name, *args, **kwargs):
        owner = _torch_owner()
        if op_name == "linear":
            if owner is not None:
                return _dtensor_linear(owner.nn.functional.linear, *args)
        if op_name == "embedding":
            if owner is not None:
                weight, indices, pad, max_norm, norm_type, scale_grad, sparse = args
                return _dtensor_embedding(
                    owner.nn.functional.embedding, indices, weight,
                    padding_idx=pad, max_norm=max_norm, norm_type=norm_type,
                    scale_grad_by_freq=scale_grad, sparse=sparse,
                )
        if op_name == "layer_norm":
            if owner is not None:
                x_arg, norm_shape, w_arg, b_arg, eps_arg = args
                return _dtensor_layer_norm(
                    owner.nn.functional.layer_norm, x_arg, norm_shape, w_arg, b_arg, eps_arg
                )
        raise NotImplementedError(f"Unsupported DTensor native op dispatch {op_name!r}")

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        fname = getattr(func, "__name__", "")
        if fname in ("add",):
            _check_no_mixed_tensor_and_dtensor("add.Tensor", args, kwargs)
            a, b = args[0], args[1]
            alpha = kwargs.get("alpha", 1)
            if alpha != 1:
                b = b * alpha
            return a + b
        if fname in ("sub",):
            _check_no_mixed_tensor_and_dtensor("sub.Tensor", args, kwargs)
            a, b = args[0], args[1]
            alpha = kwargs.get("alpha", 1)
            if alpha != 1:
                b = b * alpha
            return a - b
        if fname in ("mul", "multiply"):
            _check_no_mixed_tensor_and_dtensor("mul.Tensor", args, kwargs)
            return args[0] * args[1]
        if fname in ("div", "true_divide"):
            _check_no_mixed_tensor_and_dtensor("div.Tensor", args, kwargs)
            return args[0] / args[1]
        if fname == "sum":
            _check_no_mixed_tensor_and_dtensor("sum", args, kwargs)
            return args[0].sum(*args[1:], **kwargs)
        if fname == "t":
            return args[0].t()
        if fname == "transpose":
            return args[0].transpose(*args[1:], **kwargs)
        if fname == "permute":
            return args[0].permute(*args[1:], **kwargs)
        if fname == "linear":
            return _dtensor_linear(func, *args, **kwargs)
        if fname == "layer_norm":
            return _dtensor_layer_norm(func, *args, **kwargs)
        if fname == "dropout":
            return _dtensor_dropout(func, *args, **kwargs)
        if fname == "embedding":
            return _dtensor_embedding(func, *args, **kwargs)
        if fname in ("clone", "detach", "contiguous"):
            return getattr(args[0], fname)(*args[1:], **kwargs)
        _check_no_mixed_tensor_and_dtensor(fname or "op", args, kwargs)
        # Fallback for unary/view ops on a single DTensor preserving non-sharded axes
        dt_args = [a for a in args if isinstance(a, DTensor)]
        if len(dt_args) == 1:
            dt0 = dt_args[0]
            raw_args = tuple(a._local_tensor if isinstance(a, DTensor) else a for a in args)
            raw_kwargs = {k: (v._local_tensor if isinstance(v, DTensor) else v) for k, v in kwargs.items()}
            res = func(*raw_args, **raw_kwargs)
            if isinstance(res, jt.Var):
                same_shape = tuple(res.shape) == tuple(dt0._local_tensor.shape)
                return _build_dtensor(
                    res, dt0.device_mesh, dt0.placements,
                    global_shape=(
                        None if (dt0._dtensor_shape_inferred or not same_shape)
                        else dt0._dtensor_global_shape
                    ),
                    global_stride=dt0._dtensor_global_stride if same_shape else None,
                )
            return res
        raise NotImplementedError(f"DTensor operator {fname!r} is not implemented for placements")

    def tolist(self):
        return self._local_tensor.tolist()

    def numpy(self):
        return self._local_tensor.numpy()

    def __repr__(self):
        return f"DTensor(local_tensor={self._local_tensor!r}, device_mesh={self.device_mesh!r}, placements={self.placements!r})"

    def __getattr__(self, name):
        local = self.__dict__.get("_local_tensor")
        if local is not None:
            return getattr(local, name)
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("Unable to avoid copy while creating an array as requested.")
        array = self._local_tensor.__array__(dtype=dtype)
        return array.copy() if copy else array


def _dtensor_linear(raw_linear, input_arg, weight_arg, bias_arg=None):
    _check_no_mixed_tensor_and_dtensor("linear", (input_arg, weight_arg, bias_arg))
    dt_ref = weight_arg if isinstance(weight_arg, DTensor) else input_arg
    mesh = dt_ref.device_mesh
    x_dt = (
        input_arg
        if isinstance(input_arg, DTensor)
        else DTensor.from_local(input_arg, mesh, (Replicate(),))
    )
    w_dt = (
        weight_arg
        if isinstance(weight_arg, DTensor)
        else DTensor.from_local(weight_arg, mesh, (Replicate(),))
    )
    b_dt = (
        None
        if bias_arg is None
        else (
            bias_arg
            if isinstance(bias_arg, DTensor)
            else DTensor.from_local(bias_arg, mesh, (Replicate(),))
        )
    )
    x_p = x_dt.placements[0]
    w_p = w_dt.placements[0]
    out_features = w_dt._dtensor_global_shape[0]
    out_global_shape = tuple(x_dt._dtensor_global_shape[:-1]) + (out_features,)

    # Case 1: ColwiseParallel (x: Replicate or Shard(non-last), w: Shard(0))
    if isinstance(w_p, Shard) and _normalize_dim(w_p.dim, 2) == 0:
        if isinstance(x_p, Partial) or (isinstance(x_p, Shard) and _normalize_dim(x_p.dim, x_dt.ndim) == x_dt.ndim - 1):
            x_dt = x_dt.redistribute(mesh, (Replicate(),))
            x_p = x_dt.placements[0]
        if not isinstance(x_p, Replicate):
            # Input sharded on batch/seq dim while weight sharded on out dim requires gathering weight or x
            x_dt = x_dt.redistribute(mesh, (Replicate(),))
        b_local = None
        if b_dt is not None:
            if not (isinstance(b_dt.placements[0], Shard) and _normalize_dim(b_dt.placements[0].dim, 1) == 0):
                b_dt = b_dt.redistribute(mesh, (Shard(0),))
            b_local = b_dt._local_tensor
        y_local = raw_linear(x_dt._local_tensor, w_dt._local_tensor, b_local)
        return _build_dtensor(y_local, mesh, (Shard(len(out_global_shape) - 1),), global_shape=out_global_shape)

    # Case 2: RowwiseParallel (x: Shard(last), w: Shard(1))
    if isinstance(w_p, Shard) and _normalize_dim(w_p.dim, 2) == 1:
        last_dim = x_dt.ndim - 1
        if not (isinstance(x_p, Shard) and _normalize_dim(x_p.dim, x_dt.ndim) == last_dim):
            x_dt = x_dt.redistribute(mesh, (Shard(last_dim),))
        y_partial = raw_linear(x_dt._local_tensor, w_dt._local_tensor, None)
        out_dt = _build_dtensor(y_partial, mesh, (Partial("sum"),), global_shape=out_global_shape)
        if b_dt is not None:
            out_dt = out_dt.redistribute(mesh, (Replicate(),))
            b_rep = b_dt if isinstance(b_dt.placements[0], Replicate) else b_dt.redistribute(mesh, (Replicate(),))
            y_full = out_dt._local_tensor + b_rep._local_tensor
            return _build_dtensor(y_full, mesh, (Replicate(),), global_shape=out_global_shape)
        return out_dt

    # Case 3: Replicated weight (x: Replicate or Shard(non-last), w: Replicate)
    if not isinstance(w_p, Replicate):
        w_dt = w_dt.redistribute(mesh, (Replicate(),))
    if isinstance(x_p, Partial) or (isinstance(x_p, Shard) and _normalize_dim(x_p.dim, x_dt.ndim) == x_dt.ndim - 1):
        x_dt = x_dt.redistribute(mesh, (Replicate(),))
        x_p = x_dt.placements[0]
    b_local = None
    if b_dt is not None:
        b_rep = b_dt if isinstance(b_dt.placements[0], Replicate) else b_dt.redistribute(mesh, (Replicate(),))
        b_local = b_rep._local_tensor
    y_local = raw_linear(x_dt._local_tensor, w_dt._local_tensor, b_local)
    return _build_dtensor(y_local, mesh, (x_p,), global_shape=out_global_shape)


def _dtensor_layer_norm(raw_ln, input_arg, normalized_shape, weight=None, bias=None, eps=1e-5):
    _check_no_mixed_tensor_and_dtensor("layer_norm", (input_arg, weight, bias))
    dt_ref = next(a for a in (input_arg, weight, bias) if isinstance(a, DTensor))
    mesh = dt_ref.device_mesh
    x_dt = input_arg if isinstance(input_arg, DTensor) else DTensor.from_local(input_arg, mesh, (Replicate(),))
    norm_ndim = len(tuple(normalized_shape))
    x_p = x_dt.placements[0]
    if isinstance(x_p, Partial) or (
        isinstance(x_p, Shard) and _normalize_dim(x_p.dim, x_dt.ndim) >= x_dt.ndim - norm_ndim
    ):
        x_dt = x_dt.redistribute(mesh, (Replicate(),))
        x_p = x_dt.placements[0]
    w_local = None
    if weight is not None:
        w_dt = weight if isinstance(weight, DTensor) else DTensor.from_local(weight, mesh, (Replicate(),))
        if not isinstance(w_dt.placements[0], Replicate):
            w_dt = w_dt.redistribute(mesh, (Replicate(),))
        w_local = w_dt._local_tensor
    b_local = None
    if bias is not None:
        b_dt = bias if isinstance(bias, DTensor) else DTensor.from_local(bias, mesh, (Replicate(),))
        if not isinstance(b_dt.placements[0], Replicate):
            b_dt = b_dt.redistribute(mesh, (Replicate(),))
        b_local = b_dt._local_tensor
    y_local = raw_ln(x_dt._local_tensor, normalized_shape, w_local, b_local, eps)
    return _build_dtensor(y_local, mesh, (x_p,), global_shape=x_dt._dtensor_global_shape)


def _dtensor_dropout(raw_dropout, input_arg, p=0.5, training=True, inplace=False):
    _check_no_mixed_tensor_and_dtensor("dropout", (input_arg,))
    x_dt = input_arg
    if isinstance(x_dt.placements[0], Partial):
        x_dt = x_dt.redistribute(x_dt.device_mesh, (Replicate(),))
    y_local = raw_dropout(x_dt._local_tensor, p=p, training=training, inplace=False)
    return _build_dtensor(y_local, x_dt.device_mesh, x_dt.placements, global_shape=x_dt._dtensor_global_shape)


def _dtensor_embedding(raw_emb, indices_arg, weight_arg, **kwargs):
    _check_no_mixed_tensor_and_dtensor("embedding", (indices_arg, weight_arg))
    dt_ref = weight_arg if isinstance(weight_arg, DTensor) else indices_arg
    mesh = dt_ref.device_mesh
    idx_dt = indices_arg if isinstance(indices_arg, DTensor) else DTensor.from_local(indices_arg, mesh, (Replicate(),))
    w_dt = weight_arg if isinstance(weight_arg, DTensor) else DTensor.from_local(weight_arg, mesh, (Replicate(),))
    if not isinstance(idx_dt.placements[0], Replicate):
        idx_dt = idx_dt.redistribute(mesh, (Replicate(),))
    w_p = w_dt.placements[0]
    emb_dim = w_dt._dtensor_global_shape[1]
    out_global = tuple(idx_dt._dtensor_global_shape) + (emb_dim,)
    if isinstance(w_p, Shard) and _normalize_dim(w_p.dim, 2) == 1:
        y_local = raw_emb(idx_dt._local_tensor, w_dt._local_tensor, **kwargs)
        return _build_dtensor(y_local, mesh, (Shard(len(out_global) - 1),), global_shape=out_global)
    if not isinstance(w_p, Replicate):
        w_dt = w_dt.redistribute(mesh, (Replicate(),))
    y_local = raw_emb(idx_dt._local_tensor, w_dt._local_tensor, **kwargs)
    return _build_dtensor(y_local, mesh, (Replicate(),), global_shape=out_global)


def _copy_preserving_device(src_var):
    from jittor._core.var import device_scope_like
    from ..torch.types import _var_is_cpu_resident
    if isinstance(src_var, jt.Var) and src_var.placement_backend < 0 and jt.flags.use_cuda and _var_is_cpu_resident(src_var):
        with jt.no_grad(), jt.flag_scope(use_cuda=0):
            out = jt.Var.copy(src_var)
            out.sync()
            setattr(out, "_jittor_torch_force_cpu", True)
        jt.Var.stop_grad(out)
        return out
    with jt.no_grad(), device_scope_like(src_var, prefer_reference=True):
        out = jt.Var.copy(src_var)
    jt.Var.stop_grad(out)
    return out


def _wrap_distributed_local(local_var, want_torch_tensor, orig_rg, ref_var=None):
    owner = _torch_owner() if want_torch_tensor else None
    ref = local_var if ref_var is None else ref_var
    if owner is not None:
        from jittor._core.var import device_scope_like
        from ..torch.frontend import tensor_frontend
        from ..torch.tensor_state import set_requires_grad_raw
        from ..torch.types import _var_is_cpu_resident
        is_cpu_forced = isinstance(ref, jt.Var) and ref.placement_backend < 0 and jt.flags.use_cuda and _var_is_cpu_resident(ref)
        with jt.no_grad(), tensor_frontend(owner.Tensor, like=ref):
            if is_cpu_forced:
                with jt.flag_scope(use_cuda=0):
                    out = jt.Var.copy(local_var)
                    out.sync()
                    setattr(out, "_jittor_torch_force_cpu", True)
            else:
                with device_scope_like(ref, prefer_reference=True):
                    out = jt.Var.copy(local_var)
        jt.Var.stop_grad(out)
        set_requires_grad_raw(jt, out, orig_rg)
        return out
    if orig_rg:
        jt.Var.start_grad(local_var)
    else:
        jt.Var.stop_grad(local_var)
    return local_var


def distribute_tensor(tensor, device_mesh=None, placements=None, src_data_rank=0, **kwargs):
    mesh = device_mesh or DeviceMesh(
        "cuda" if getattr(jt, "has_cuda", 0) else "cpu", (0,))
    placement_values = tuple(placements or (Replicate(),))
    src_var = tensor._local_tensor if getattr(type(tensor), "_is_dtensor_class", False) else tensor
    owner = _torch_owner()
    want_torch_tensor = owner is not None and isinstance(src_var, owner.Tensor)
    orig_rg = bool(getattr(src_var, "requires_grad", False))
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
            det_src = src_var.detach() if hasattr(src_var, "detach") else src_var
            clean_src = _copy_preserving_device(det_src)
            if mesh_ranks.size > 1:
                from jittor.distributed import broadcast
                with jt.no_grad():
                    bcast = broadcast(clean_src, src=int(mesh_ranks[src_idx]), group=mesh.get_group())
                    # Execute the collective in program order so lazy evaluation
                    # cannot reorder it against surrounding direct NCCL calls.
                    bcast.sync()
                local_tensor = _copy_preserving_device(bcast)
            else:
                local_tensor = clean_src
        else:
            det_src = src_var.detach() if hasattr(src_var, "detach") else src_var
            local_tensor = _copy_preserving_device(det_src)
        local_tensor = _wrap_distributed_local(local_tensor, want_torch_tensor, orig_rg, ref_var=src_var)
        return _build_dtensor(local_tensor, mesh, placement_values, global_shape=global_shape)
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
    det_src = src_var.detach() if hasattr(src_var, "detach") else src_var
    clean_src = _copy_preserving_device(det_src)
    with jt.no_grad():
        if src_data_rank is not None:
            src_idx = int(src_data_rank)
            if src_idx < 0 or src_idx >= world_size:
                raise ValueError("src_data_rank must be a valid mesh-local rank")
            if world_size > 1:
                from jittor.distributed import broadcast
                clean_src = broadcast(clean_src, src=int(mesh_ranks[src_idx]), group=mesh.get_group())
                # Execute the collective in program order so lazy evaluation
                # cannot reorder it against surrounding direct NCCL calls.
                clean_src.sync()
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
                    parts.append(clean_src[tuple(sl)])
            if parts:
                piece = jt.concat(parts, dim=dim) if len(parts) > 1 else parts[0]
            else:
                sl = [slice(None)] * len(global_shape)
                sl[dim] = slice(0, 0)
                piece = clean_src[tuple(sl)]
            local_tensor = _copy_preserving_device(piece)
            local_tensor = _wrap_distributed_local(local_tensor, want_torch_tensor, orig_rg, ref_var=src_var)
            return _build_dtensor(local_tensor, mesh, placement_values, global_shape=global_shape)
        rs, re = _split_ranges(dim_size, world_size)[local_rank]
        slices = [slice(None)] * len(global_shape)
        slices[dim] = slice(rs, re)
        local_tensor = _copy_preserving_device(clean_src[tuple(slices)])
    local_tensor = _wrap_distributed_local(local_tensor, want_torch_tensor, orig_rg, ref_var=src_var)
    return _build_dtensor(local_tensor, mesh, placement_values, global_shape=global_shape)


def _replicate_unsharded_module_params(submod, mesh):
    owner = _torch_owner()
    param_cls = owner.nn.Parameter if owner is not None else None
    for pname, param in list(submod.named_parameters(recurse=False)):
        if param is None or is_dtensor(param):
            continue
        rg = bool(param.requires_grad)
        rep_dt = distribute_tensor(param.detach(), mesh, (Replicate(),))
        wrapped = param_cls(rep_dt, requires_grad=rg) if param_cls is not None else rep_dt
        setattr(submod, pname, wrapped)
    if hasattr(submod, "named_buffers"):
        non_persist = getattr(submod, "_non_persistent_buffers_set", set())
        for bname, buf in list(submod.named_buffers(recurse=False)):
            if buf is None or is_dtensor(buf):
                continue
            rep_buf = distribute_tensor(buf.detach(), mesh, (Replicate(),))
            if hasattr(submod, "register_buffer"):
                submod.register_buffer(bname, rep_buf, persistent=(bname not in non_persist))
            else:
                setattr(submod, bname, rep_buf)


def distribute_module(module, device_mesh=None, partition_fn=None, input_fn=None,
                      output_fn=None, **kwargs):
    if getattr(module, "_distribute_module_applied", False):
        raise RuntimeError(
            "distribute_module should only be called once on a module, "
            "but it has already been called on this module!"
        )
    mesh = device_mesh or DeviceMesh(
        "cuda" if getattr(jt, "has_cuda", 0) else "cpu", (0,))
    for name, submod in module.named_modules():
        if partition_fn is not None:
            partition_fn(name, submod, mesh)
        _replicate_unsharded_module_params(submod, mesh)
    if input_fn is not None:
        module.register_forward_pre_hook(lambda mod, inputs: input_fn(mod, inputs, mesh))
    if output_fn is not None:
        module.register_forward_hook(lambda mod, inputs, outputs: output_fn(mod, outputs, mesh))
    object.__setattr__(module, "_distribute_module_applied", True)
    object.__setattr__(module, "_dtensor_device_mesh", mesh)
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


def _slice_array_for_placements(array, mesh, placements):
    pls = tuple(placements or (Replicate(),))
    global_shape = tuple(int(d) for d in array.shape)
    shard_pls = [(axis, p) for axis, p in enumerate(pls) if isinstance(p, Shard)]
    if not shard_pls:
        return array, global_shape
    mesh_arr = np.asarray(mesh.mesh)
    coord = mesh.get_coordinate()
    if coord is None:
        return array, global_shape
    sliced = array
    for axis, p in shard_pls:
        if axis >= mesh_arr.ndim:
            continue
        dim = int(p.dim)
        if dim < 0:
            dim += len(global_shape)
        if 0 <= dim < len(global_shape):
            axis_size = int(mesh_arr.shape[axis])
            local_idx = int(coord[axis])
            rs, re = _split_ranges(int(sliced.shape[dim]), axis_size)[local_idx]
            sl = [slice(None)] * sliced.ndim
            sl[dim] = slice(rs, re)
            sliced = sliced[tuple(sl)]
    return np.ascontiguousarray(sliced), global_shape


def _dtensor_from_array(array, device_mesh=None, placements=None, dtype=None):
    mesh = device_mesh or DeviceMesh(
        "cuda" if getattr(jt, "has_cuda", 0) else "cpu", (0,))
    pls = tuple(placements or (Replicate(),))
    local_arr, global_shape = _slice_array_for_placements(np.asarray(array), mesh, pls)
    owner = _torch_owner()
    if owner is not None:
        from ..torch.frontend import tensor_frontend
        with tensor_frontend(owner.Tensor):
            tensor = jt.array(local_arr)
    else:
        tensor = jt.array(local_arr)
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
    if hasattr(tensor, "detach"):
        tensor = tensor.detach()
    jt.Var.stop_grad(tensor)
    if mesh.device_type == "cuda" and getattr(jt, "has_cuda", 0) and hasattr(tensor, "cuda"):
        tensor = tensor.cuda()
    elif mesh.device_type == "cpu" and hasattr(tensor, "cpu"):
        tensor = tensor.cpu()
    return _build_dtensor(tensor, mesh, pls, global_shape=global_shape)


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
