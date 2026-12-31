"""Import graph for DDP communication hooks.

The default ``allreduce_hook`` is usable with ``register_comm_hook``; compression
and PowerSGD hooks remain explicit NotImplementedError stubs so unsupported
compression never silently acts like an uncompressed all-reduce.
"""
from types import ModuleType


def _unsupported(*args, **kwargs):
    raise NotImplementedError(
        "Jittor torch DDP communication hooks are not implemented; use the default all-reduce"
    )


class _ImmediateFuture:
    def __init__(self, value):
        self._value = value

    def wait(self):
        return self._value

    def value(self):
        return self._value

    def then(self, callback):
        return _ImmediateFuture(callback(self))


def allreduce_hook(process_group, bucket):
    tensor = bucket.buffer() if hasattr(bucket, "buffer") else bucket
    import jittor as jt
    from .context import get_install_context
    dist = getattr(get_install_context(jt).target_namespace, "distributed", None)
    if dist is not None and dist.is_initialized():
        group = process_group if process_group is not None else dist.group.WORLD
        ws = dist.get_world_size(group)
        if ws > 1:
            dist.all_reduce(tensor, group=group)
            tensor.div_(ws)
    return _ImmediateFuture(tensor)


class PowerSGDState:
    def __init__(self, *args, **kwargs):
        _unsupported()


class PostLocalSGDState:
    def __init__(self, *args, **kwargs):
        _unsupported()


def install_ddp_comm_hooks(module_map, algorithms):
    root_name = "torch.distributed.algorithms.ddp_comm_hooks"
    root = module_map.setdefault(root_name, ModuleType(root_name))
    root.__path__ = []
    algorithms.ddp_comm_hooks = root
    for suffix, names in (
        ("default_hooks", (
            "fp16_compress_hook", "bf16_compress_hook",
            "fp16_compress_wrapper", "bf16_compress_wrapper",
        )),
        ("powerSGD_hook", ("powerSGD_hook", "batched_powerSGD_hook")),
        ("post_localSGD_hook", ("post_localSGD_hook",)),
    ):
        name = root_name + "." + suffix
        module = module_map.setdefault(name, ModuleType(name))
        for attr in names:
            setattr(module, attr, _unsupported)
        if suffix == "default_hooks":
            module.allreduce_hook = allreduce_hook
        elif suffix == "powerSGD_hook":
            module.PowerSGDState = PowerSGDState
        elif suffix == "post_localSGD_hook":
            module.PostLocalSGDState = PostLocalSGDState
        setattr(root, suffix, module)
