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


def _prepare_input_tensor(tensor, mesh, input_layout, desired_layout):
    from .dtensor import DTensor, is_dtensor
    if not is_dtensor(tensor):
        if input_layout is None:
            return tensor
        tensor = DTensor.from_local(tensor, mesh, (input_layout,), run_check=False)
    if desired_layout is not None and tensor.placements != (desired_layout,):
        tensor = tensor.redistribute(mesh, (desired_layout,))
    return tensor


def _prepare_output_tensor(outputs, mesh, output_layout, use_local_output):
    from .dtensor import is_dtensor
    if is_dtensor(outputs):
        if output_layout is not None and outputs.placements != (output_layout,):
            outputs = outputs.redistribute(mesh, (output_layout,))
        return outputs.to_local() if use_local_output else outputs
    return outputs


def _shard_module_params(submod, mesh, weight_placement, bias_placement, src_data_rank=0):
    from .dtensor import _torch_owner, distribute_tensor, is_dtensor
    owner = _torch_owner()
    param_cls = owner.nn.Parameter if owner is not None else None
    w = getattr(submod, "weight", None)
    if w is not None and not is_dtensor(w):
        rg = bool(w.requires_grad)
        dt_w = distribute_tensor(w.detach(), mesh, (weight_placement,), src_data_rank=src_data_rank)
        setattr(submod, "weight", param_cls(dt_w, requires_grad=rg) if param_cls is not None else dt_w)
    b = getattr(submod, "bias", None)
    if b is not None and not is_dtensor(b) and bias_placement is not None:
        rg = bool(b.requires_grad)
        dt_b = distribute_tensor(b.detach(), mesh, (bias_placement,), src_data_rank=src_data_rank)
        setattr(submod, "bias", param_cls(dt_b, requires_grad=rg) if param_cls is not None else dt_b)


class ColwiseParallel(compat_types.ParallelStyle):
    def __init__(self, *, input_layouts=None, output_layouts=None, use_local_output=True):
        super().__init__()
        from .dtensor import Replicate, Shard
        self.input_layouts = input_layouts or Replicate()
        self.output_layouts = output_layouts or Shard(-1)
        self.desired_input_layouts = Replicate()
        self.use_local_output = bool(use_local_output)

    def _partition_fn(self, name, module, device_mesh):
        from .dtensor import Shard
        cls_name = type(module).__name__
        if cls_name == "Embedding":
            _shard_module_params(module, device_mesh, Shard(1), None, self.src_data_rank)
        elif hasattr(module, "weight"):
            _shard_module_params(module, device_mesh, Shard(0), Shard(0), self.src_data_rank)

    def _input_fn(self, mod, inputs, device_mesh):
        if not inputs:
            return inputs
        x = _prepare_input_tensor(inputs[0], device_mesh, self.input_layouts, self.desired_input_layouts)
        return (x,) + tuple(inputs[1:])

    def _output_fn(self, mod, outputs, device_mesh):
        return _prepare_output_tensor(outputs, device_mesh, self.output_layouts, self.use_local_output)

    def _apply(self, module, device_mesh):
        from .dtensor import distribute_module
        return distribute_module(
            module, device_mesh, self._partition_fn, self._input_fn, self._output_fn
        )


class RowwiseParallel(compat_types.ParallelStyle):
    def __init__(self, *, input_layouts=None, output_layouts=None, use_local_output=True):
        super().__init__()
        from .dtensor import Replicate, Shard
        self.input_layouts = input_layouts or Shard(-1)
        self.output_layouts = output_layouts or Replicate()
        self.desired_input_layouts = Shard(-1)
        self.use_local_output = bool(use_local_output)

    def _partition_fn(self, name, module, device_mesh):
        from .dtensor import Replicate, Shard
        cls_name = type(module).__name__
        if cls_name == "Embedding":
            _shard_module_params(module, device_mesh, Shard(0), None, self.src_data_rank)
            self.desired_input_layouts = Replicate()
        elif hasattr(module, "weight"):
            _shard_module_params(module, device_mesh, Shard(1), Replicate(), self.src_data_rank)

    def _input_fn(self, mod, inputs, device_mesh):
        if not inputs:
            return inputs
        x = _prepare_input_tensor(inputs[0], device_mesh, self.input_layouts, self.desired_input_layouts)
        return (x,) + tuple(inputs[1:])

    def _output_fn(self, mod, outputs, device_mesh):
        return _prepare_output_tensor(outputs, device_mesh, self.output_layouts, self.use_local_output)

    def _apply(self, module, device_mesh):
        from .dtensor import distribute_module
        return distribute_module(
            module, device_mesh, self._partition_fn, self._input_fn, self._output_fn
        )


class SequenceParallel(compat_types.ParallelStyle):
    def __init__(self, *, sequence_dim=1, use_local_output=False):
        super().__init__()
        from .dtensor import Shard
        self.sequence_sharding = Shard(sequence_dim)
        self.use_local_output = bool(use_local_output)

    def _replicate_module_fn(self, name, module, device_mesh):
        from .dtensor import Replicate
        if hasattr(module, "weight") or hasattr(module, "bias"):
            _shard_module_params(module, device_mesh, Replicate(), Replicate(), self.src_data_rank)

    def _input_fn(self, mod, inputs, device_mesh):
        if not inputs:
            return inputs
        x = _prepare_input_tensor(inputs[0], device_mesh, self.sequence_sharding, self.sequence_sharding)
        return (x,) + tuple(inputs[1:])

    def _output_fn(self, mod, outputs, device_mesh):
        return _prepare_output_tensor(outputs, device_mesh, None, self.use_local_output)

    def _apply(self, module, device_mesh):
        from .dtensor import distribute_module
        return distribute_module(
            module, device_mesh, self._replicate_module_fn, self._input_fn, self._output_fn
        )


class PrepareModuleInput(compat_types.ParallelStyle):
    def __init__(self, *, input_layouts=None, desired_input_layouts=None,
                 input_kwarg_layouts=None, desired_input_kwarg_layouts=None,
                 use_local_output=False):
        super().__init__()
        self.input_layouts = (input_layouts,) if not isinstance(input_layouts, (tuple, list, type(None))) else tuple(input_layouts or ())
        self.desired_input_layouts = (
            (desired_input_layouts,)
            if not isinstance(desired_input_layouts, (tuple, list, type(None)))
            else tuple(desired_input_layouts or ())
        )
        self.input_kwarg_layouts = dict(input_kwarg_layouts or {})
        self.desired_input_kwarg_layouts = dict(desired_input_kwarg_layouts or {})
        self.use_local_output = bool(use_local_output)

    def _prepare_input_fn(self, inputs, device_mesh):
        out = list(inputs)
        for idx in range(min(len(out), len(self.input_layouts))):
            in_l = self.input_layouts[idx]
            des_l = self.desired_input_layouts[idx] if idx < len(self.desired_input_layouts) else None
            out[idx] = _prepare_input_tensor(out[idx], device_mesh, in_l, des_l)
            if self.use_local_output and hasattr(out[idx], "to_local"):
                out[idx] = out[idx].to_local()
        return tuple(out)

    def _apply(self, module, device_mesh):
        module.register_forward_pre_hook(lambda mod, inp: self._prepare_input_fn(inp, device_mesh))
        return module


class PrepareModuleOutput(compat_types.ParallelStyle):
    def __init__(self, *, output_layouts, desired_output_layouts, use_local_output=True):
        super().__init__()
        self.output_layouts = output_layouts
        self.desired_output_layouts = desired_output_layouts
        self.use_local_output = bool(use_local_output)

    def _prepare_out_fn(self, outputs, device_mesh):
        out = _prepare_input_tensor(outputs, device_mesh, self.output_layouts, self.desired_output_layouts)
        return out.to_local() if (self.use_local_output and hasattr(out, "to_local")) else out

    def _apply(self, module, device_mesh):
        module.register_forward_hook(lambda mod, inp, out: self._prepare_out_fn(out, device_mesh))
        return module


class PrepareModuleInputOutput(compat_types.ParallelStyle):
    def __init__(self, *, input_layouts=None, desired_input_layouts=None,
                 input_kwarg_layouts=None, desired_input_kwarg_layouts=None,
                 use_local_input=False, output_layouts=None,
                 desired_output_layouts=None, use_local_output=True):
        super().__init__()
        self._in_style = PrepareModuleInput(
            input_layouts=input_layouts,
            desired_input_layouts=desired_input_layouts,
            input_kwarg_layouts=input_kwarg_layouts,
            desired_input_kwarg_layouts=desired_input_kwarg_layouts,
            use_local_output=use_local_input,
        )
        self._out_style = PrepareModuleOutput(
            output_layouts=output_layouts,
            desired_output_layouts=desired_output_layouts,
            use_local_output=use_local_output,
        )

    def _apply(self, module, device_mesh):
        self._in_style._apply(module, device_mesh)
        self._out_style._apply(module, device_mesh)
        return module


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
                          Fidelity.APPROXIMATE,
                          "1D tensor-parallel parameter sharding and input/output DTensor hooks over DeviceMesh")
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
