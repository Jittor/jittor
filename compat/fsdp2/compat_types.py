"""Lightweight FSDP, tensor-parallel, and checkpoint compatibility types."""

import contextlib
import enum


class FSDPMeshInfo:
    def __init__(self, mesh=None, shard_mesh_dim=None, replicate_mesh_dim=None,
                 shard_mesh_size=1, replicate_mesh_size=1, **kwargs):
        self.mesh = mesh
        self.shard_mesh_dim = shard_mesh_dim
        self.replicate_mesh_dim = replicate_mesh_dim
        self.shard_mesh_size = shard_mesh_size
        self.replicate_mesh_size = replicate_mesh_size
        for k, v in kwargs.items():
            setattr(self, k, v)


class ShardPlacementResult:
    def __init__(self, shard_dim=None, placements=None, **kwargs):
        self.shard_dim = shard_dim
        self.placements = tuple(placements or ())
        for k, v in kwargs.items():
            setattr(self, k, v)


def _get_mesh_info(mesh=None, dp_mesh_dims=None, **kwargs):
    return FSDPMeshInfo(
        mesh=mesh,
        shard_mesh_dim=getattr(dp_mesh_dims, "shard", None),
        replicate_mesh_dim=getattr(dp_mesh_dims, "replicate", None),
    )


class FSDPState:
    pass


TrainingState = enum.Enum("TrainingState", {"IDLE": "idle", "FORWARD": "forward", "BACKWARD": "backward"})
FSDP_WRAPPED_MODULE = "_fsdp_wrapped_module"


class DTensorSpec:
    def __init__(self, mesh=None, placements=None, tensor_meta=None, **kwargs):
        self.mesh = mesh
        self.device_mesh = mesh
        self.placements = tuple(placements or ())
        self.tensor_meta = tensor_meta
        for k, v in kwargs.items():
            setattr(self, k, v)


def _get_module_fsdp_state(module):
    return getattr(module, "_fsdp_state", None)


def _get_module_fsdp_state_if_fully_sharded_module(module):
    return getattr(module, "_fsdp_state", None) if getattr(module, "_is_fsdp_module", False) else None


def _is_fsdp_managed_module(module):
    return bool(getattr(module, "_is_fsdp_managed_module", False))


def _lazy_init(state, module=None):
    return state


def _get_post_forward_mesh_info(*args, **kwargs):
    return _get_mesh_info(*args, **kwargs)


def compute_local_shape_and_global_offset(global_shape, mesh, placements):
    from .dtensor import Shard, _split_ranges
    import numpy as _np

    shape = [int(x) for x in global_shape]
    offset = [0 for _ in shape]
    if mesh is not None and placements:
        coord = mesh.get_coordinate()
        mesh_arr = _np.asarray(mesh.mesh)
        if coord is not None:
            for axis, p in enumerate(placements):
                if isinstance(p, Shard) and axis < mesh_arr.ndim:
                    dim = int(p.dim)
                    if dim < 0:
                        dim += len(shape)
                    if 0 <= dim < len(shape):
                        rs, re = _split_ranges(shape[dim], int(mesh_arr.shape[axis]))[int(coord[axis])]
                        offset[dim] += rs
                        shape[dim] = max(0, re - rs)
    return tuple(shape), tuple(offset)


class ParallelStyle:
    src_data_rank = 0

    def __init__(self, *args, **kwargs):
        self.args = args
        for k, v in kwargs.items():
            setattr(self, k, v)

    def _apply(self, module, device_mesh):
        raise NotImplementedError(f"{type(self).__name__}._apply is not implemented")


def _resolve_plan_targets(root_module, module_path):
    import fnmatch

    atoms = [a for a in str(module_path).split(".") if a]
    if not atoms:
        return [root_module]
    current = [root_module]
    for atom in atoms:
        next_mods = []
        has_wild = any(ch in atom for ch in ("*", "?", "["))
        for mod in current:
            for child_name, child_mod in mod.named_children():
                if (fnmatch.fnmatchcase(child_name, atom) if has_wild else child_name == atom):
                    next_mods.append(child_mod)
        if not next_mods:
            return []
        current = next_mods
    return current


def parallelize_module(module, device_mesh=None, parallelize_plan=None,
                       src_data_rank=0, **kwargs):
    import warnings
    from .dtensor import DeviceMesh
    import jittor as _jt

    if parallelize_plan is None:
        warnings.warn(
            "No parallelize_plan is provided and auto-parallel is not supported "
            "at the moment, so this parallelize_module call will be a no-op.",
            UserWarning,
            stacklevel=2,
        )
        return module
    mesh = device_mesh or DeviceMesh(
        "cuda" if getattr(_jt, "has_cuda", 0) else "cpu", (0,)
    )
    if isinstance(parallelize_plan, ParallelStyle):
        parallelize_plan.src_data_rank = src_data_rank
        return parallelize_plan._apply(module, mesh)
    if isinstance(parallelize_plan, dict):
        for module_path, style in parallelize_plan.items():
            if not isinstance(style, (ParallelStyle, dict)):
                raise TypeError(
                    f"Expect Union[ParallelStyle, Dict[str, ParallelStyle]] for "
                    f"parallelize_plan value at {module_path!r}, {type(style)} found!"
                )
            targets = _resolve_plan_targets(module, module_path)
            if not targets:
                warnings.warn(
                    f"Parallelize plan key '{module_path}' could not be resolved: "
                    f"no matching module found.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            for submod in targets:
                parallelize_module(submod, mesh, style, src_data_rank=src_data_rank)
        return module
    raise TypeError(
        f"Expect Union[ParallelStyle, Dict[str, ParallelStyle]] for "
        f"parallelize_plan, {type(parallelize_plan)} found!"
    )


@contextlib.contextmanager
def loss_parallel(*args, **kwargs):
    yield


def _checkpoint_wrapper(module=None, *args, **kwargs):
    from .activation_checkpoint import checkpoint_wrapper
    if module is None:
        from functools import partial
        return partial(checkpoint_wrapper, *args, **kwargs)
    return checkpoint_wrapper(module, *args, **kwargs)


def _apply_activation_checkpointing(model, *args, **kwargs):
    from .activation_checkpoint import apply_activation_checkpointing
    return apply_activation_checkpointing(model, *args, **kwargs)


def _checkpoint(module, *args, **kwargs):
    from torch.utils.checkpoint import checkpoint
    return checkpoint(module, *args, **kwargs)


class ModuleWrapPolicy:
    def __init__(self, module_classes):
        self.module_classes = tuple(module_classes)

    def __call__(self, module, recurse, nonwrapped_numel):
        return True if recurse else isinstance(module, self.module_classes)


class CustomPolicy:
    def __init__(self, lambda_fn):
        self.lambda_fn = lambda_fn

    def __call__(self, module, recurse, nonwrapped_numel):
        return bool(self.lambda_fn(module, recurse, nonwrapped_numel))


_EXPORTS = (
    "FSDPMeshInfo",
    "ShardPlacementResult",
    "_get_mesh_info",
    "FSDPState",
    "TrainingState",
    "FSDP_WRAPPED_MODULE",
    "DTensorSpec",
    "_get_module_fsdp_state",
    "_get_module_fsdp_state_if_fully_sharded_module",
    "_is_fsdp_managed_module",
    "_lazy_init",
    "_get_post_forward_mesh_info",
    "compute_local_shape_and_global_offset",
    "ParallelStyle",
    "parallelize_module",
    "loss_parallel",
    "_checkpoint_wrapper",
    "_apply_activation_checkpointing",
    "_checkpoint",
    "ModuleWrapPolicy",
    "CustomPolicy",
)
