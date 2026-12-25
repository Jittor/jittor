"""Stable FSDP spelling adapters; sharding and collective math stay in owners."""
import contextlib
import enum
import threading

from . import api, common, compat_types, shard
from ..functional_collectives import AsyncCollectiveTensor
from ..torch.fidelity import Fidelity, register_fidelity

_IMPLICIT_REPLICATION_STATE = threading.local()


@contextlib.contextmanager
def implicit_replication():
    """Enable implicit replication of non-DTensor operands inside the scope."""
    prev = getattr(_IMPLICIT_REPLICATION_STATE, "enabled", False)
    _IMPLICIT_REPLICATION_STATE.enabled = True
    try:
        yield
    finally:
        _IMPLICIT_REPLICATION_STATE.enabled = prev


@contextlib.contextmanager
def enable_wrap(*args, **kwargs):
    """Legacy scope spelling; does not install implicit wrapping defaults."""
    yield


def wrap(module, *args, **kwargs):
    return api.fully_shard(module, **{
        key: value for key, value in kwargs.items()
        if key in ("mesh", "reshard_after_forward", "mp_policy", "offload_policy")
    })


def always_wrap_policy(*args, **kwargs):
    return True


def size_based_auto_wrap_policy(module, recurse, nonwrapped_numel,
                                min_num_params=1e8, *args, **kwargs):
    return bool(nonwrapped_numel >= min_num_params)


def transformer_auto_wrap_policy(module, recurse, nonwrapped_numel,
                                 transformer_layer_cls):
    return True if recurse else isinstance(module, tuple(transformer_layer_cls))


def lambda_auto_wrap_policy(module, recurse, nonwrapped_numel,
                            lambda_fn=None, *args, **kwargs):
    return True if recurse else bool(lambda_fn(module) if callable(lambda_fn) else False)


def _or_policy(module, recurse, nonwrapped_numel, policies=None, *args, **kwargs):
    return any(policy(module=module, recurse=recurse, nonwrapped_numel=nonwrapped_numel)
               for policy in (policies or ()) if callable(policy))


def _get_fsdp_states(module):
    return [getattr(child, "_fsdp_state")
            for child in shard._iter_fsdp_modules(module, True)
            if hasattr(child, "_fsdp_state")]


def _get_fsdp_handles(module):
    """The local FSDP2 implementation has no FSDP1 FlatParamHandle objects."""
    return []


def all_gather(tensor, *args, **kwargs):
    return common._all_gather_shards(tensor) if common._in_true_distributed() else tensor


def reduce_scatter(tensor, *args, **kwargs):
    return common._reduce_scatter_padded(tensor) if common._in_true_distributed() else tensor


def is_available(*args, **kwargs):
    """Compatibility namespace availability, not communicator readiness."""
    return True


def offload_wrapper(module, *args, **kwargs):
    return module


def _passthrough_decorator(function):
    return function


def register_sharding(*args, **kwargs):
    return _passthrough_decorator


def local_map(func=None, *args, **kwargs):
    if callable(func):
        return func
    return _passthrough_decorator


class CheckpointImpl(enum.Enum):
    NO_REENTRANT = "no_reentrant"
    REENTRANT = "reentrant"


class ColwiseParallel(compat_types.ParallelStyle):
    pass


class RowwiseParallel(compat_types.ParallelStyle):
    pass


class SequenceParallel(compat_types.ParallelStyle):
    pass


class PrepareModuleInput(compat_types.ParallelStyle):
    pass


class PrepareModuleOutput(compat_types.ParallelStyle):
    pass


class PrepareModuleInputOutput(compat_types.ParallelStyle):
    pass


WRAP_HELPERS = (
    "enable_wrap", "wrap", "always_wrap_policy", "size_based_auto_wrap_policy",
    "transformer_auto_wrap_policy", "lambda_auto_wrap_policy", "_or_policy",
)
PARALLEL_STYLES = (
    "ColwiseParallel", "RowwiseParallel", "SequenceParallel", "PrepareModuleInput",
    "PrepareModuleOutput", "PrepareModuleInputOutput",
)


def checkpoint_wrapper_class():
    """Return the canonical ``CheckpointWrapper`` module type."""
    from jittor.compat.fsdp2.activation_checkpoint import _get_wrapper_type
    return _get_wrapper_type()


def register_helper_fidelity():
    """Publish fidelity with the same transaction that installs these helpers."""
    wrap_prefix = "torch.distributed.fsdp.wrap."
    for name in WRAP_HELPERS:
        level = Fidelity.APPROXIMATE
        detail = "Legacy wrapping predicate/adapter; not the complete Torch auto-wrap traversal contract"
        if name == "enable_wrap":
            level = Fidelity.UNIMPLEMENTED
            detail = "Legacy no-op wrapping scope"
        register_fidelity(wrap_prefix + name, globals()[name], level, detail)
    for name in PARALLEL_STYLES:
        register_fidelity("torch.distributed.tensor.parallel." + name, globals()[name],
                          Fidelity.UNIMPLEMENTED,
                          "Configuration holder only; does not implement tensor-parallel transformation")
    for name, function, level, detail in (
        ("torch.distributed.is_available", is_available, Fidelity.APPROXIMATE,
         "Reports installed namespace availability, not backend or communicator readiness"),
        ("torch.distributed._functional_collectives.AsyncCollectiveTensor", AsyncCollectiveTensor,
         Fidelity.APPROXIMATE, "Wraps an already returned tensor; wait does not schedule or synchronize new work"),
        ("torch.distributed.algorithms._checkpoint.checkpoint_wrapper.offload_wrapper", offload_wrapper,
         Fidelity.UNIMPLEMENTED, "Legacy identity wrapper; no activation offload is performed"),
        ("torch.distributed.algorithms._checkpoint.checkpoint_wrapper.CheckpointImpl", CheckpointImpl,
         Fidelity.APPROXIMATE, "Selects the shared checkpoint mode; unsupported engine modes raise explicitly"),
        ("torch.distributed.algorithms._checkpoint.checkpoint_wrapper.checkpoint_wrapper",
         compat_types._checkpoint_wrapper, Fidelity.APPROXIMATE, "Registered module wrapper delegates to shared checkpoint; mode support follows the native engine"),
        ("torch.distributed.algorithms._checkpoint.checkpoint_wrapper.CheckpointWrapper",
         checkpoint_wrapper_class(),
         Fidelity.APPROXIMATE, "Module wrapper delegating forward to shared activation checkpointing"),
        ("torch.distributed.algorithms._checkpoint.checkpoint_wrapper.apply_activation_checkpointing",
         compat_types._apply_activation_checkpointing, Fidelity.APPROXIMATE, "Bottom-up child wrapping with callable policies; root is not wrapped"),
        ("torch.distributed.algorithms._checkpoint.checkpoint_wrapper.checkpoint",
         compat_types._checkpoint, Fidelity.APPROXIMATE, "Delegates to the shared checkpoint engine with explicit mode validation"),
        ("torch.distributed.fsdp._fully_shard._fsdp_collectives.all_gather", all_gather,
         Fidelity.APPROXIMATE, "Delegates to existing shard gather in distributed mode, otherwise returns input"),
        ("torch.distributed.fsdp._fully_shard._fsdp_collectives.reduce_scatter", reduce_scatter,
         Fidelity.APPROXIMATE, "Delegates to existing padded reduce-scatter in distributed mode, otherwise returns input"),
        ("torch.distributed.tensor.experimental.register_sharding", register_sharding,
         Fidelity.UNIMPLEMENTED, "Import-time no-op sharding registration decorator"),
        ("torch.distributed.tensor.experimental.local_map", local_map,
         Fidelity.UNIMPLEMENTED, "Import-time no-op local_map decorator"),
    ):
        register_fidelity(name, function, level, detail)
