"""Module-owned Torch neural-network implementations and layer templates."""
import collections.abc as _collections_abc
import contextlib as _contextlib
import itertools as _itertools
import math as _math
from numbers import Real as _Real
import jittor as jt
from jittor import nn
import jittor as _jt
import jittor as _jtm
import copy as _copy
import copy as _copy2
import types as _types_nn_private
import warnings
import operator
from ...context import get_install_context
from ..._dispatch_mode import _active_threads, any_torch_dispatch_mode_on_stack
from ...types import (
    _device_type_name,
    _dtype_to_str,
    _normalize_device_arg,
    in_meta_device_context,
)
from jittor._core.flags import _output_requires_grad as _output_requires_grad_fn
from jittor._runtime.dispatch import try_dispatch as _try_dispatch
from ...tensor_state import latest_optimizer
from ...grad import _clip_grad_norm_device
from ...fx.proxy import wrap as _fx_wrap
from ....diagnostics import EXPECTED, swallowed
from .... import fsdp_hooks as _fsdp_hooks
from .... import collectives as _collectives
from .module_methods import _materialize_parameters_fast
from .rnn import PackedSequence, _rnn_pad_sequence
from jittor.nn.utils.weight_norm import (
    _ensure_reparam_hook,
    _norm_except_dim,
    _normalized_weight,
    remove_weight_norm as _native_remove_weight_norm,
    weight_norm as _native_weight_norm,
)

def _ddp_world_size():
    return _collectives._world_size()

def _adapt_extra(template, registry):
    if not issubclass(template, jt.Module):
        return template
    return get_install_context(registry.target_namespace).state["nn_class_adapter"](template)

def fuse_conv_bn_weights(conv_w, conv_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b, transpose=False):
    """Fuse inference BatchNorm statistics into convolution parameters."""
    w_dtype = conv_w.dtype
    b_dtype = conv_b.dtype if conv_b is not None else w_dtype
    bias_requires_grad = conv_b.requires_grad if conv_b is not None else False
    if conv_b is None:
        conv_b = bn_rm.new_zeros(bn_rm.shape, requires_grad=False)
    if bn_w is None:
        bn_w = bn_rm.new_ones(bn_rm.shape)
    if bn_b is None:
        bn_b = bn_rm.new_zeros(bn_rm.shape)
    inv_std = (bn_rv + bn_eps).rsqrt()
    shape = ([1, -1] if transpose else [-1, 1]) + [1] * (len(conv_w.shape) - 2)
    weight = (conv_w * (bn_w * inv_std).reshape(shape)).to(dtype=w_dtype)
    bias = ((conv_b - bn_rm) * inv_std * bn_w + bn_b).to(dtype=b_dtype)
    parameter = get_install_context(jt).target_namespace.nn.Parameter
    return parameter(weight, conv_w.requires_grad), parameter(bias, bias_requires_grad)


def fuse_conv_bn_eval(conv, bn, transpose=False):
    if conv.training or bn.training:
        raise AssertionError("Fusion only for eval!")
    if bn.running_mean is None or bn.running_var is None:
        raise AssertionError("BatchNorm running statistics are required")
    fused = _copy.deepcopy(conv)
    fused.weight, fused.bias = fuse_conv_bn_weights(
        fused.weight, fused.bias, bn.running_mean, bn.running_var,
        bn.eps, bn.weight, bn.bias, transpose)
    return fused


def fuse_linear_bn_weights(linear_w, linear_b, bn_rm, bn_rv, bn_eps, bn_w, bn_b):
    """Fuse inference BatchNorm statistics into Linear layer parameters."""
    w_dtype = linear_w.dtype
    b_dtype = linear_b.dtype if linear_b is not None else w_dtype
    bias_requires_grad = linear_b.requires_grad if linear_b is not None else False
    if linear_b is None:
        linear_b = bn_rm.new_zeros(bn_rm.shape, requires_grad=False)
    if bn_w is None:
        bn_w = bn_rm.new_ones(bn_rm.shape)
    if bn_b is None:
        bn_b = bn_rm.new_zeros(bn_rm.shape)
    bn_scale = bn_w * (bn_rv + bn_eps).rsqrt()
    fused_w = (linear_w * bn_scale.unsqueeze(-1)).to(dtype=w_dtype)
    fused_b = ((linear_b - bn_rm) * bn_scale + bn_b).to(dtype=b_dtype)
    parameter = get_install_context(jt).target_namespace.nn.Parameter
    return parameter(fused_w, linear_w.requires_grad), parameter(fused_b, bias_requires_grad)


def fuse_linear_bn_eval(linear, bn):
    if linear.training or bn.training:
        raise AssertionError("Fusion only for eval!")
    if linear.out_features != bn.num_features and bn.num_features != 1:
        raise AssertionError(
            f"To fuse, linear.out_features == bn.num_features or bn.num_features == 1, "
            f"got linear.out_features={linear.out_features} and bn.num_features={bn.num_features}"
        )
    if bn.running_mean is None or bn.running_var is None:
        raise AssertionError("bn.running_mean and bn.running_var must not be None")
    fused = _copy.deepcopy(linear)
    fused.weight, fused.bias = fuse_linear_bn_weights(
        fused.weight, fused.bias, bn.running_mean, bn.running_var,
        bn.eps, bn.weight, bn.bias)
    return fused


def _parallel_device_index(dev, target):
    if isinstance(dev, int):
        return dev
    dev_obj = target.device(dev)
    if dev_obj.type == "cpu":
        return -1
    return 0 if dev_obj.index is None else int(dev_obj.index)


def _validate_cuda_device_ids(device_ids, target):
    count = int(target.cuda.device_count())
    for idx in device_ids:
        if idx < 0 or idx >= count:
            raise AssertionError("Invalid device id")


class _DataParallel(nn.Module):
    def __init__(self, module, device_ids=None, output_device=None, dim=0):
        super().__init__()
        target = get_install_context(_jt).target_namespace
        if not bool(target.cuda.is_available()):
            self.module = module
            self.device_ids = []
            return
        if device_ids is None:
            resolved_ids = list(range(int(target.cuda.device_count())))
        else:
            resolved_ids = [_parallel_device_index(x, target) for x in device_ids]
        if output_device is None:
            resolved_out = resolved_ids[0]
        else:
            resolved_out = _parallel_device_index(output_device, target)
        self.dim = int(dim)
        self.module = module
        self.device_ids = resolved_ids
        self.output_device = resolved_out
        self.src_device_obj = target.device("cuda", self.device_ids[0])
        _validate_cuda_device_ids(self.device_ids, target)
        if len(self.device_ids) == 1:
            self.module.to(self.src_device_obj)

    def execute(self, *inputs, **kwargs):
        if not self.device_ids:
            return self.module(*inputs, **kwargs)
        target = get_install_context(_jt).target_namespace
        for t in _itertools.chain(self.module.parameters(), self.module.buffers()):
            if isinstance(t, _jt.Var) and t.device != self.src_device_obj:
                raise RuntimeError(
                    f"module must have its parameters and buffers on device "
                    f"{self.src_device_obj} (device_ids[0]) but found one of "
                    f"them on device: {t.device}"
                )
        scattered_inputs, scattered_kwargs = _parallel_scatter_kwargs(
            inputs, kwargs, self.device_ids, self.dim
        )
        if not scattered_inputs and not scattered_kwargs:
            scattered_inputs = ((),)
            scattered_kwargs = ({},)
        if len(self.device_ids) == 1:
            with target.cuda.device(self.src_device_obj):
                out = self.module(*scattered_inputs[0], **scattered_kwargs[0])
            if self.output_device == self.device_ids[0]:
                return out
            return _parallel_gather([out], self.output_device, self.dim)
        import copy as _copy_dp
        used_devs = self.device_ids[:len(scattered_inputs)]
        outputs = []
        for idx, dev_id in enumerate(used_devs):
            dev_obj = target.device("cuda", dev_id)
            replica = self.module if idx == 0 else _copy_dp.deepcopy(self.module).to(dev_obj)
            with target.cuda.device(dev_obj):
                outputs.append(replica(*scattered_inputs[idx], **scattered_kwargs[idx]))
        return _parallel_gather(outputs, self.output_device, self.dim)

    forward = execute


def _parallel_data_parallel(module, inputs, device_ids=None, output_device=None,
                            dim=0, module_kwargs=None):
    target = get_install_context(_jt).target_namespace
    if not bool(target.cuda.is_available()):
        raise RuntimeError("device type could not be determined")
    if not isinstance(inputs, tuple):
        inputs = (inputs,) if inputs is not None else ()
    module_kwargs = {} if module_kwargs is None else dict(module_kwargs)
    if device_ids is None:
        resolved_ids = list(range(int(target.cuda.device_count())))
    else:
        resolved_ids = [_parallel_device_index(x, target) for x in device_ids]
    if not resolved_ids:
        return module(*inputs, **module_kwargs)
    if output_device is None:
        resolved_out = resolved_ids[0]
    else:
        resolved_out = _parallel_device_index(output_device, target)
    _validate_cuda_device_ids(resolved_ids, target)
    src_dev = target.device("cuda", resolved_ids[0])
    for t in _itertools.chain(module.parameters(), module.buffers()):
        if isinstance(t, _jt.Var) and t.device != src_dev:
            raise RuntimeError(
                f"module must have its parameters and buffers on device "
                f"{src_dev} (device_ids[0]) but found one of them on device: {t.device}"
            )
    scattered_inputs, scattered_kwargs = _parallel_scatter_kwargs(
        inputs, module_kwargs, resolved_ids, dim
    )
    if not scattered_inputs and not scattered_kwargs:
        scattered_inputs = ((),)
        scattered_kwargs = ({},)
    if len(resolved_ids) == 1:
        with target.cuda.device(src_dev):
            out = module(*scattered_inputs[0], **scattered_kwargs[0])
        if resolved_out == resolved_ids[0]:
            return out
        return _parallel_gather([out], resolved_out, dim)
    import copy as _copy_dp
    used_devs = resolved_ids[:len(scattered_inputs)]
    outputs = []
    for idx, dev_id in enumerate(used_devs):
        dev_obj = target.device("cuda", dev_id)
        replica = module if idx == 0 else _copy_dp.deepcopy(module).to(dev_obj)
        with target.cuda.device(dev_obj):
            outputs.append(replica(*scattered_inputs[idx], **scattered_kwargs[idx]))
    return _parallel_gather(outputs, resolved_out, dim)


def _ddp_input_to(value, device, tree_map):
    if isinstance(value, _jt.Var):
        return value if value.device == device else value.to(device)
    if isinstance(value, PackedSequence):
        return value if value.data.device == device else value.to(device)
    if isinstance(value, tuple) and isinstance(getattr(type(value), "_fields", None), tuple):
        return type(value)(*tree_map(lambda leaf: _ddp_input_to(leaf, device, tree_map), tuple(value)))
    return value


_DDP_INSTANCE_ORDINAL = _itertools.count(0)


class _DistributedDataParallel(_DataParallel):
    """DDP with parameter broadcast, gradient all-reduce, comm hooks, and logging."""

    require_backward_grad_sync = True

    def __init__(self, module, *args, **kwargs):
        nn.Module.__init__(self)
        self.module = module
        torch = get_install_context(_jt).target_namespace

        raw_device_ids = kwargs.get("device_ids", args[0] if len(args) > 0 else None)
        raw_output_device = kwargs.get("output_device", args[1] if len(args) > 1 else None)
        dim = int(kwargs.get("dim", args[2] if len(args) > 2 else 0))
        broadcast_buffers = bool(kwargs.get(
            "broadcast_buffers", args[3] if len(args) > 3 else True))
        process_group_arg = kwargs.get(
            "process_group", args[4] if len(args) > 4 else None)
        bucket_mb_raw = kwargs.get("bucket_cap_mb", args[5] if len(args) > 5 else None)
        find_unused_parameters = bool(kwargs.get(
            "find_unused_parameters", args[6] if len(args) > 6 else False))
        gradient_as_bucket_view = bool(kwargs.get(
            "gradient_as_bucket_view", args[8] if len(args) > 8 else False))
        static_graph = bool(kwargs.get(
            "static_graph", args[9] if len(args) > 9 else False))
        mixed_precision = kwargs.get(
            "mixed_precision", args[12] if len(args) > 12 else None)

        self._jittor_ddp_input_device = None
        if raw_device_ids is not None:
            dev_list = list(raw_device_ids)
            if len(dev_list) > 1:
                raise ValueError(
                    "device_ids can only be None or contain a single element."
                )
            if len(dev_list) == 1:
                device = dev_list[0]
                if isinstance(device, int):
                    exemplar = next(iter(module.parameters()), None)
                    if exemplar is None:
                        buffers = getattr(module, "buffers", None)
                        if callable(buffers):
                            exemplar = next(iter(buffers()), None)
                            if isinstance(exemplar, tuple):
                                exemplar = exemplar[1]
                    device_type = (
                        exemplar.device.type
                        if exemplar is not None and hasattr(exemplar, "device")
                        else "cuda"
                    )
                    dev_obj = torch.device(device_type, device)
                    norm_id = int(device)
                else:
                    dev_obj = torch.device(device)
                    norm_id = 0 if dev_obj.index is None else int(dev_obj.index)
                self._jittor_ddp_input_device = dev_obj
                self.device_ids = [norm_id]
            else:
                self.device_ids = []
        else:
            self.device_ids = None

        if raw_output_device is not None:
            self.output_device = _parallel_device_index(raw_output_device, torch)
        elif self.device_ids:
            self.output_device = self.device_ids[0]
        else:
            self.output_device = None

        if bucket_mb_raw is not None and float(bucket_mb_raw) == 0.0:
            raise AssertionError("bucket_cap_mb should be set by now")
        first_bucket_bytes = 1 << 20 if bucket_mb_raw is None else None
        eager_first_bucket_bytes = 256 << 10 if bucket_mb_raw is None else None
        eager_bucket_mb = 96.0 if bucket_mb_raw is None else float(bucket_mb_raw)
        bucket_mb = 25.0 if bucket_mb_raw is None else float(bucket_mb_raw)
        if not _math.isfinite(bucket_mb):
            raise ValueError("bucket_cap_mb must be finite")

        dist_ns = getattr(torch, "distributed", None)
        if process_group_arg is not None:
            resolved_pg = process_group_arg
            from jittor import distributed as _dist
            world_size = int(_dist.get_world_size(process_group_arg))
            ranks = getattr(process_group_arg, "ranks", None)
            src_rank = int(ranks[0]) if ranks else 0
        else:
            resolved_pg = (
                getattr(dist_ns.group, "WORLD", None)
                if dist_ns is not None and hasattr(dist_ns, "group")
                else None
            )
            if resolved_pg is None:
                dist_api = get_install_context(_jt).state.get("distributed_api")
                if dist_api is not None:
                    resolved_pg = dist_api.get("world_group")
            world_size = _ddp_world_size()
            src_rank = 0

        self.dim = dim
        self.broadcast_buffers = broadcast_buffers
        self.process_group = resolved_pg
        self.bucket_bytes_cap = int(bucket_mb * 1024 * 1024)
        self.find_unused_parameters = find_unused_parameters
        self.require_backward_grad_sync = True
        self.require_forward_param_sync = True
        self.gradient_as_bucket_view = gradient_as_bucket_view
        self.static_graph = False
        self.mixed_precision = mixed_precision
        self.is_multi_device_module = False
        self._comm_hook = None
        self._comm_hook_state = None
        self._runtime_logging_sample_rate = 1
        self._iteration = 0

        params = tuple(p for p in self._jittor_ddp_named_parameters() if isinstance(p, _jt.Var))
        state = _types_nn_private.SimpleNamespace(
            instance_ordinal=next(_DDP_INSTANCE_ORDINAL),
            sync_enabled=True,
            world_size=world_size,
            process_group=process_group_arg,
            src_rank=src_rank,
            find_unused_parameters=find_unused_parameters,
            parameters=params,
            bucket_cap_bytes=max(1, self.bucket_bytes_cap),
            first_bucket_bytes=first_bucket_bytes,
            eager_bucket_cap_bytes=max(1, int(eager_bucket_mb * 1024**2)),
            eager_first_bucket_bytes=eager_first_bucket_bytes,
            has_unsynced_grads=False,
        )
        object.__setattr__(self, "_jittor_ddp_state", state)
        if static_graph:
            self._set_static_graph()
        with self._jittor_ddp_device_context():
            self._jittor_ddp_broadcast_parameters()
        self._jittor_ddp_mark_parameters()

    def _jittor_ddp_device_context(self):
        device = self._jittor_ddp_input_device
        if device is not None and device.type == "cuda" and device.index is not None:
            torch = get_install_context(_jt).target_namespace
            return torch.cuda.device(device)
        return _contextlib.nullcontext()

    def execute(self, *args, **kwargs):
        self._iteration += 1
        with self._jittor_ddp_device_context():
            if self.require_forward_param_sync:
                self._jittor_ddp_broadcast_buffers()
            device = self._jittor_ddp_input_device
            if device is not None:
                from torch.utils._pytree import tree_map
                args, kwargs = tree_map(
                    lambda value: _ddp_input_to(value, device, tree_map), (args, kwargs))
            return self.module(*args, **kwargs)

    forward = execute

    def _jittor_ddp_broadcast_values(self, values):
        if not values:
            return
        state = self._jittor_ddp_state
        if state.world_size <= 1:
            return
        if state.process_group is None:
            _collectives._broadcast_from_rank0_many(values)
            return
        from jittor import distributed as _dist
        for value in values:
            result = _dist.broadcast(value, src=state.src_rank, group=state.process_group)
            if result is not None and result is not value:
                value.assign(result)

    def _jittor_ddp_broadcast_buffers(self):
        if not self.broadcast_buffers or self._jittor_ddp_state.world_size <= 1:
            return
        buffers = getattr(self.module, "buffers", None)
        if callable(buffers):
            values = []
            for buffer in buffers():
                buffer = buffer[1] if isinstance(buffer, tuple) else buffer
                if isinstance(buffer, _jt.Var):
                    values.append(buffer)
            self._jittor_ddp_broadcast_values(values)

    def _jittor_ddp_named_parameters(self):
        named = getattr(self.module, "named_parameters", None)
        if callable(named):
            for item in named():
                yield item[1] if isinstance(item, tuple) else item
            return
        for p in self.module.parameters():
            yield p

    def _jittor_ddp_broadcast_parameters(self):
        if self._jittor_ddp_state.world_size <= 1:
            return
        values = [p for p in self._jittor_ddp_named_parameters() if isinstance(p, _jt.Var)]
        buffers = getattr(self.module, "buffers", None)
        if self.broadcast_buffers and callable(buffers):
            for b in buffers():
                b = b[1] if isinstance(b, tuple) else b
                if isinstance(b, _jt.Var):
                    values.append(b)
        self._jittor_ddp_broadcast_values(values)
        _jt.sync_all()

    def _jittor_ddp_mark_parameters(self):
        state = self._jittor_ddp_state
        for index, p in enumerate(self._jittor_ddp_named_parameters()):
            if not isinstance(p, _jt.Var):
                continue
            try:
                object.__setattr__(p, "_jittor_ddp_state", state)
                object.__setattr__(p, "_jittor_ddp_order", index)
            except EXPECTED as exc:
                swallowed(
                    "torch/installers/nn.py DDP: mark parameter %d for "
                    "gradient all-reduce" % index, exc,
                    "that parameter's gradient will NOT be synchronised, "
                    "so this rank's copy of it will diverge")

    @_contextlib.contextmanager
    def no_sync(self):
        """Context manager to skip gradient synchronization during accumulation."""
        state = self._jittor_ddp_state
        old_sync = state.sync_enabled
        old_req = self.require_backward_grad_sync
        state.sync_enabled = False
        self.require_backward_grad_sync = False
        try:
            yield
        finally:
            state.sync_enabled = old_sync
            self.require_backward_grad_sync = old_req

    @_contextlib.contextmanager
    def join(self, divide_by_initial_world_size=True, enable=True,
             throw_on_early_termination=False):
        del divide_by_initial_world_size, enable, throw_on_early_termination
        yield

    def register_comm_hook(self, state, hook):
        if not callable(hook):
            raise TypeError("Communication hook must be callable.")
        if getattr(hook, "__name__", "") == "_unsupported":
            hook(state, None)
        self._comm_hook_state = state
        self._comm_hook = hook
        return None

    def _set_ddp_runtime_logging_sample_rate(self, sample_rate):
        rate = int(sample_rate)
        if rate < 1:
            raise ValueError(
                "DDP runtime logging sample rate should be equal or greater than 1"
            )
        self._runtime_logging_sample_rate = rate

    def _check_global_requires_backward_grad_sync(self, is_joined_rank=False):
        del is_joined_rank
        return bool(self.require_backward_grad_sync)

    def _set_static_graph(self):
        self.static_graph = True

    def _get_ddp_logging_data(self):
        import os as _os_ddp
        torch = get_install_context(_jt).target_namespace
        dist_ns = getattr(torch, "distributed", None)
        backend_name = "undefined"
        rank = 0
        world_size = self._jittor_ddp_state.world_size
        if dist_ns is not None and dist_ns.is_initialized():
            backend_name = str(dist_ns.get_backend(self.process_group))
            rank = int(dist_ns.get_rank(self.process_group))
            world_size = int(dist_ns.get_world_size(self.process_group))
        elif self.process_group is not None and hasattr(self.process_group, "_get_backend_name"):
            backend_name = str(self.process_group._get_backend_name())
        params = list(self._jittor_ddp_state.parameters)
        total_bytes = sum(int(p.numel()) * int(p.element_size()) for p in params)
        dtypes = sorted({str(p.dtype) for p in params})
        has_sync_bn = any(
            type(sub).__name__ == "SyncBatchNorm"
            for _, sub in self.module.named_modules()
        )
        comm_hook_name = (
            getattr(self._comm_hook, "__qualname__", getattr(self._comm_hook, "__name__", ""))
            if self._comm_hook is not None else ""
        )
        data = {
            "backend_name": backend_name,
            "broadcast_buffers": int(self.broadcast_buffers),
            "bucket_cap_bytes": int(self.bucket_bytes_cap),
            "bucket_sizes": str([total_bytes]) if total_bytes else "[]",
            "comm_hook": comm_hook_name,
            "cuda_visible_devices": _os_ddp.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "device_ids": "" if self.device_ids is None else ", ".join(str(d) for d in self.device_ids),
            "dtypes": ", ".join(dtypes),
            "find_unused_parameters": int(self.find_unused_parameters),
            "gradient_as_bucket_view": int(self.gradient_as_bucket_view),
            "has_sync_bn": int(has_sync_bn),
            "is_multi_device_module": int(self.is_multi_device_module),
            "iteration": int(self._iteration),
            "master_addr": _os_ddp.environ.get("MASTER_ADDR", ""),
            "master_port": _os_ddp.environ.get("MASTER_PORT", ""),
            "module_name": type(self.module).__name__,
            "num_parameter_tensors": len(params),
            "output_device": -1 if self.output_device is None else int(self.output_device),
            "rank": rank,
            "torch_distributed_debug": _os_ddp.environ.get("TORCH_DISTRIBUTED_DEBUG", ""),
            "total_parameter_size_bytes": total_bytes,
            "world_size": world_size,
        }
        if "nccl" in backend_name:
            data.update({
                "nccl_async_error_handling": _os_ddp.environ.get("TORCH_NCCL_ASYNC_ERROR_HANDLING", ""),
                "nccl_blocking_wait": _os_ddp.environ.get("TORCH_NCCL_BLOCKING_WAIT", ""),
                "nccl_debug": _os_ddp.environ.get("NCCL_DEBUG", ""),
                "nccl_ib_timeout": _os_ddp.environ.get("NCCL_IB_TIMEOUT", ""),
                "nccl_nthreads": _os_ddp.environ.get("NCCL_NTHREADS", ""),
                "nccl_socket_ifname": _os_ddp.environ.get("NCCL_SOCKET_IFNAME", ""),
            })
        else:
            data.update({
                "gloo_device_transport": "",
                "gloo_num_threads": "",
                "gloo_socket_ifname": _os_ddp.environ.get("GLOO_SOCKET_IFNAME", ""),
            })
        return data


class _DDPNoSync:
    def __init__(self, ddp):
        self._ddp = ddp
        self._previous = None

    def __enter__(self):
        state = self._ddp._jittor_ddp_state
        self._previous = state.sync_enabled
        state.sync_enabled = False
        self._ddp.require_backward_grad_sync = False
        return None

    def __exit__(self, *exc_info):
        state = self._ddp._jittor_ddp_state
        state.sync_enabled = self._previous
        self._ddp.require_backward_grad_sync = bool(self._previous)
        return False


def _flex_attention(*args, **kwargs):
    from .flex_attention import flex_attention as _impl
    return _impl(*args, **kwargs)


_GRADS_OF_STATE_CLS = None
_GRADS_OF_PROTOCOL_FN = None


def _single_optimizer_grads(opt, frontend, params):
    """Resolve optimizer and published gradients once per clipping call."""
    from jittor.optim.base import Optimizer
    from ...tensor_state import get_tensor_state
    from ..tensor.autograd_api import _grad_get

    if getattr(opt.find_grad, "__func__", None) is not Optimizer.find_grad:
        return None
    # A missing .grad consults every other live optimizer in registration
    # order. Keep that protocol, and any custom accessors, on the slow path.
    for ref in get_tensor_state(jt).active_optimizers:
        other = ref()
        if other is not None and other is not opt:
            return None
    canonical = (frontend.Tensor, frontend.nn.Parameter)
    if any(type(p) not in canonical for p in params):
        return None
    if any(getattr(cls.grad, "fget", None) is not _grad_get for cls in canonical):
        return None

    # In the usual training loop the optimizer and .grad publish exactly
    # the same objects in parameter order. In that case shape/device checks
    # cannot change the result (a rejected slot falls back to .grad).
    # Compare live identities, never a snapshot from a previous step.
    if len(opt.param_groups) == 1:
        group = opt.param_groups[0]
        slots = group.get("grads")
        owned = group.get("params")
        if (type(slots) is list and type(owned) is list
                and len(slots) == len(owned) == len(params)):
            from ...optimizer_adam import _grad_slot_protocol_intact
            from ...tensor_object_state import TensorObjectState
            if _grad_slot_protocol_intact(frontend):
                for p, owner, grad in zip(params, owned, slots):
                    if p is not owner:
                        break
                    state = p.__dict__.get("_torch_object_state")
                    if type(state) is not TensorObjectState or state.grad is not grad:
                        break
                else:
                    # The live slots say nothing about parameters removed
                    # since find_grad last populated its cache.
                    if opt._grad_map:
                        opt._grad_map = {}
                    return [g for g in slots if g is not None]

    # find_grad rebuilds the entire map on each miss so that in-place edits
    # to parameter groups are visible. Take one fresh snapshot here. Never
    # cache negative results across calls.
    opt._build_grad_map()
    by_id = opt._grad_map
    out = []
    for p in params:
        grad = by_id.get(id(p))
        if grad is None:
            grad = getattr(p, "_torch_grad", None)
        if grad is not None:
            out.append(grad)
    return out


def _grads_of(params):
    global _GRADS_OF_STATE_CLS, _GRADS_OF_PROTOCOL_FN
    _context = get_install_context(jt)
    _torch_target = _context.target_namespace
    tensor_types = (getattr(_torch_target, "Tensor"), getattr(_torch_target.nn, "Parameter"))
    for parameter in params:
        if not isinstance(parameter, (jt.Var,) + tensor_types):
            raise AttributeError("'%s' object has no attribute 'grad'" % type(parameter).__name__)
    opt = latest_optimizer(_torch_target)
    if opt is not None and isinstance(params, (list, tuple)) and len(params) > 1:
        batch = _single_optimizer_grads(opt, _torch_target, params)
        if batch is not None:
            return batch
    if opt is None:
        state_cls = _GRADS_OF_STATE_CLS
        proto_fn = _GRADS_OF_PROTOCOL_FN
        if state_cls is None:
            from ...tensor_object_state import TensorObjectState as state_cls
            from ...optimizer_adam import _grad_slot_protocol_intact as proto_fn
            _GRADS_OF_STATE_CLS = state_cls
            _GRADS_OF_PROTOCOL_FN = proto_fn
        if proto_fn(_torch_target):
            canonical = (_torch_target.Tensor, _torch_target.nn.Parameter)
            out = []
            for p in params:
                if type(p) in canonical:
                    st = p.__dict__.get("_torch_object_state")
                    if type(st) is state_cls:
                        gg = st.grad
                        if gg is not None:
                            out.append(gg)
                        continue
                gg = getattr(p, "grad", None)
                if gg is not None:
                    out.append(gg)
            return out
    out = []
    for p in params:
        gg = None
        if opt is not None:
            try: gg = opt.find_grad(p)
            except EXPECTED as exc:
                swallowed("torch/installers/nn.py _grads_of: gg = opt.find_grad(p)", exc)
                gg = None
        if gg is None:
            gg = getattr(p, "grad", None)
        if gg is not None:
            out.append(gg)
    return out


def _parameters_are_sharded(parameters):
    """True when these gradients are FSDP *shards*.

    Each rank then holds a different slice of the same logical
    gradient, so the norm has to be combined across ranks before the
    root is taken -- otherwise every rank clips by its own slice's
    norm, which is always too small, and each scales by a different
    coefficient. For DDP the answer is False and must stay False: its
    ranks already hold the same averaged gradient, so reducing would
    count one norm N times.

    Asked through the seam rather than by importing fsdp2, which sits
    above this file (jittor/compat/fsdp_hooks.py).
    """
    fsdp = _fsdp_hooks.provider()
    if fsdp is None:
        return False
    for p in parameters:
        if isinstance(p, _jt.Var) and fsdp.is_fsdp_managed_param(p):
            return True
    return False


def _as_frontend_norm_tensor(total_norm):
    tensor_type = get_install_context(_jt).state["Var"]
    if isinstance(total_norm, tensor_type):
        return total_norm
    return tensor_type(total_norm)


def clip_grad_norm_(parameters, max_norm, norm_type=2.0,
                    error_if_nonfinite=False, **k):
    if isinstance(parameters, _jt.Var):
        parameters = [parameters]
    else:
        parameters = _materialize_parameters_fast(parameters)
    grads = _grads_of(parameters)
    max_norm = float(max_norm)
    norm_type = float(norm_type)
    # Run device reduction and frontend wrapping under no_grad so the returned
    # norm is always a detached leaf torch.Tensor (matching PyTorch), even for
    # empty or native-Var gradient lists.
    with _jt.no_grad():
        total_norm = _clip_grad_norm_device(
            grads, max_norm, norm_type, error_if_nonfinite,
            shard_reduce=_parameters_are_sharded(parameters))
        return _as_frontend_norm_tensor(total_norm)


def clip_grad_value_(parameters, clip_value, **k):
    if isinstance(parameters, _jt.Var):
        parameters = [parameters]
    else:
        parameters = _materialize_parameters_fast(parameters)
    clip_value = float(clip_value)
    for g in _grads_of(parameters):
        g.update(g.clamp(-clip_value, clip_value))


def weight_norm(module, name="weight", dim=0):
    return _native_weight_norm(module, name, dim)


def remove_weight_norm(module, name="weight"):
    from ..compat_final_batch45 import compat_remove_weight_norm
    return compat_remove_weight_norm(module, name, _native_remove_weight_norm)

def _l2_normalize(x, eps):
    return x / (_jt.sqrt((x * x).sum()) + eps)


def spectral_norm(module, name="weight", n_power_iterations=1, eps=1e-12, dim=None):
    from ...frontend import tensor_frontend
    w = getattr(module, name)
    if dim is None:
        is_transposed = bool(getattr(module, "transposed", False)) or type(module).__name__.startswith("ConvTranspose")
        sdim = 1 if is_transposed else 0
    else:
        sdim = int(dim)
    if sdim < 0:
        sdim += w.ndim
    def _to_mat(W):
        if sdim == 0:
            return W.reshape(W.shape[0], -1)
        perm = [sdim] + [d for d in range(W.ndim) if d != sdim]
        return W.permute(*perm).reshape(W.shape[sdim], -1)
    wmat = _to_mat(w)
    h, wd = int(wmat.shape[0]), int(wmat.shape[1])
    try: delattr(module, name)
    except (AttributeError, TypeError) as exc: swallowed("torch/installers/nn.py spectral_norm: delattr(module, name)", exc)
    # Re-register the original Parameter object so any pre-created optimizer
    # stays bound to `weight_orig`.
    module.register_parameter(name + "_orig", w)
    with _jt.no_grad(), tensor_frontend(type(w), device=w.device):
        u_init = _l2_normalize(_jt.randn(h, dtype=w.dtype), eps)
        wm_det = wmat.detach()
        v_init = _l2_normalize(_jt.matmul(wm_det.transpose(0, 1), u_init), eps)
        u_init = _l2_normalize(_jt.matmul(wm_det, v_init), eps)
        u_init = u_init.clone().detach()
        v_init = v_init.clone().detach()
        u_init.stop_grad()
        v_init.stop_grad()
    module.register_buffer(name + "_u", u_init)
    module.register_buffer(name + "_v", v_init)
    def _recompute(mod, do_power_iteration=None):
        W = getattr(mod, name + "_orig"); Wm = _to_mat(W)
        u_buf = getattr(mod, name + "_u"); v_buf = getattr(mod, name + "_v")
        if do_power_iteration is None:
            do_power_iteration = bool(getattr(mod, "training", True))
        with _jt.no_grad():
            uu = u_buf.detach()
            vv = v_buf.detach()
            if do_power_iteration:
                Wm_det = Wm.detach()
                for _ in range(max(1, n_power_iterations)):
                    vv = _l2_normalize(_jt.matmul(Wm_det.transpose(0, 1), uu), eps)
                    uu = _l2_normalize(_jt.matmul(Wm_det, vv), eps)
                u_next = uu.clone().detach()
                v_next = vv.clone().detach()
                u_next.stop_grad()
                v_next.stop_grad()
                u_buf.update(u_next)                  # warm-start next forward
                v_buf.update(v_next)
            # Keep an independent detached snapshot for sigma so a subsequent
            # forward's u_buf/v_buf update never invalidates this graph's saved tensors.
            uu_snap = uu.clone().detach()
            vv_snap = vv.clone().detach()
            uu_snap.stop_grad()
            vv_snap.stop_grad()
        sigma = _jt.matmul(uu_snap.reshape(1, -1), _jt.matmul(Wm, vv_snap.reshape(-1, 1)))
        neww = W / sigma                          # sigma is 1-element -> scalar divide
        neww.persistent = False
        setattr(mod, name, neww)
    _recompute._spectral_norm_name = name
    _ensure_reparam_hook(module).append(_recompute)
    _recompute(module, do_power_iteration=False)
    return module

def pad_sequence(sequences, batch_first=False, padding_value=0.0):
    seqs = list(sequences)
    max_len = max(int(s.shape[0]) for s in seqs)
    trailing = tuple(seqs[0].shape[1:])
    out = []
    for s in seqs:
        pl = max_len - int(s.shape[0])
        if pl > 0:
            pad = _jt.ones((pl,) + trailing, dtype=s.dtype) * padding_value
            s = _jt.concat([s, pad], dim=0)
        out.append(s)
    stacked = _jt.stack(out, dim=0)               # (B, T, *)
    return stacked if batch_first else stacked.transpose(0, 1)


def _unsupported_prune(*args, **kwargs):
    raise NotImplementedError("torch.nn.utils.prune is not supported on jittor backend")


class BasePruningMethod:
    PRUNING_TYPE = "unstructured"

    def __call__(self, module, inputs):
        return inputs

    @classmethod
    def apply(cls, module, name, *args, **kwargs):
        return _unsupported_prune(module, name, *args, **kwargs)

    def remove(self, module):
        return module


class L1Unstructured(BasePruningMethod):
    PRUNING_TYPE = "unstructured"


class RandomUnstructured(BasePruningMethod):
    PRUNING_TYPE = "unstructured"


class LnStructured(BasePruningMethod):
    PRUNING_TYPE = "structured"


class RandomStructured(BasePruningMethod):
    PRUNING_TYPE = "structured"


def _resolve_parent(module, name):
    parts = str(name).split(".")
    parent = module
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def swap_tensor(module, name, tensor):
    parent, leaf = _resolve_parent(module, name)
    old = getattr(parent, leaf, None)
    setattr(parent, leaf, tensor)
    return old


class CELU(nn.Module):
    def __init__(self, alpha=1.0, inplace=False):
        super().__init__()
        self.alpha = alpha
        self.inplace = inplace
    def execute(self, x):
        from .functional import _api_F_celu
        return _api_F_celu(x, self.alpha, self.inplace)


class SELU(nn.Module):
    def __init__(self, inplace=False):
        super().__init__()
        self.inplace = inplace
    def execute(self, x):
        from .functional import _selu
        return _selu(x, self.inplace)


class Softsign(nn.Module):
    def __init__(self): super().__init__()
    def execute(self, x): return x / (1 + _jt.abs(x))


class Tanhshrink(nn.Module):
    def __init__(self): super().__init__()
    def execute(self, x): return x - _jt.tanh(x)


class Softplus(nn.Module):
    def __init__(self, beta=1.0, threshold=20.0): super().__init__(); self.beta=beta; self.threshold=threshold
    def execute(self, x):
        bx = self.beta * x
        return _jt.ternary(bx > self.threshold, x, _jt.log1p(_jt.exp(bx)) / self.beta)


class Hardshrink(nn.Module):
    def __init__(self, lambd=0.5): super().__init__(); self.lambd=lambd
    def execute(self, x): return x * ((x > self.lambd) | (x < -self.lambd)).float()


class Softshrink(nn.Module):
    def __init__(self, lambd=0.5): super().__init__(); self.lambd=lambd
    def execute(self, x):
        lambd = self.lambd
        return _jt.ternary(
            x > lambd,
            x - lambd,
            _jt.ternary(x < -lambd, x + lambd, _jt.ternary(x != x, x, 0.0)),
        )


class Hardtanh(nn.Module):
    def __init__(self, min_val=-1.0, max_val=1.0, inplace=False,
                 min_value=None, max_value=None):
        super().__init__()
        if min_value is not None:
            warnings.warn("min_value is deprecated; use min_val", FutureWarning, stacklevel=2)
            min_val = min_value
        if max_value is not None:
            warnings.warn("max_value is deprecated; use max_val", FutureWarning, stacklevel=2)
            max_val = max_value
        if max_val <= min_val:
            raise AssertionError(f"max_val ({max_val}) must be greater than min_val ({min_val})")
        self.min_val = min_val
        self.max_val = max_val
        self.inplace = inplace

    def execute(self, input):
        from .functional import _hardtanh
        return _hardtanh(input, self.min_val, self.max_val, self.inplace)

    def extra_repr(self):
        inplace = ", inplace=True" if self.inplace else ""
        return f"min_val={self.min_val}, max_val={self.max_val}{inplace}"


class Identity(nn.Module):
    def __init__(self, *a, **k): super().__init__()
    def execute(self, x): return x


class ModuleDict(nn.Module):
    def __init__(self, modules=None):
        super().__init__()
        if modules:
            self.update(modules)
    def update(self, modules):
        items = modules.items() if hasattr(modules, "items") else modules
        for k, v in items:
            self[k] = v
    def __setitem__(self, key, module):
        self.add_module(key, module)
    def clear(self):
        self._modules.clear()
    def __getitem__(self, key):
        return self._modules[key]
    def __delitem__(self, key):
        del self._modules[key]
    def __contains__(self, key):
        return key in self._modules
    def __len__(self):
        return len(self._modules)
    def __iter__(self):
        return iter(self._modules)
    # torch returns the live dict views of ``_modules``: they support set
    # operations (``keys() & other``) and follow later insertions/deletions.
    def keys(self):
        return _collections_abc.KeysView(self)
    def values(self):
        return _collections_abc.ValuesView(self)
    def items(self):
        return _collections_abc.ItemsView(self)
    def pop(self, key):
        v = self[key]
        del self[key]
        return v


@jt.no_grad()
def _conv_reset_parameters(self):
    from jittor._core.var import device_scope_like

    torch_init = get_install_context(jt).target_namespace.nn.init
    weight = self.weight
    with device_scope_like(weight):
        torch_init.kaiming_uniform_(weight, a=_math.sqrt(5))
    if self.bias is not None:
        fan_in, _ = torch_init._calculate_fan_in_and_fan_out(weight)
        if fan_in != 0:
            bound = 1.0 / _math.sqrt(fan_in)
            with device_scope_like(self.bias):
                torch_init.uniform_(self.bias, -bound, bound)


@jt.no_grad()
def _linear_reset_parameters(self):
    from jittor._core.var import device_scope_like

    torch_init = get_install_context(jt).target_namespace.nn.init
    weight = self.weight
    with device_scope_like(weight):
        torch_init.kaiming_uniform_(weight, a=_math.sqrt(5))
    if self.bias is not None:
        fan_in, _ = torch_init._calculate_fan_in_and_fan_out(weight)
        bound = 1.0 / _math.sqrt(fan_in) if fan_in > 0 else 0.0
        with device_scope_like(self.bias):
            torch_init.uniform_(self.bias, -bound, bound)


@jt.no_grad()
def _layer_norm_reset_parameters(self):
    from jittor._core.var import device_scope_like

    torch_init = get_install_context(jt).target_namespace.nn.init
    if isinstance(self.weight, jt.Var):
        with device_scope_like(self.weight):
            torch_init.ones_(self.weight)
    if isinstance(self.bias, jt.Var):
        with device_scope_like(self.bias):
            torch_init.zeros_(self.bias)


@jt.no_grad()
def _embedding_reset_parameters(self):
    from jittor._core.var import device_scope_like

    torch_init = get_install_context(jt).target_namespace.nn.init
    weight = self.weight
    with device_scope_like(weight):
        before = weight._saved_storage_version() if hasattr(weight, "_saved_storage_version") else None
        torch_init.normal_(weight)
        if self.padding_idx is not None:
            after = weight._saved_storage_version() if hasattr(weight, "_saved_storage_version") else None
            if before is None or after != before:
                was_trainable = bool(weight.requires_grad)
                index = self.padding_idx
                if isinstance(index, float):
                    raise IndexError("only integers, slices (`:`), ellipsis (`...`), None and "
                                     "long or byte Variables are valid indices (got float)")
                if isinstance(index, jt.Var):
                    if index.dtype.is_float():
                        raise IndexError("tensors used as indices must be long, int, byte or bool tensors")
                    index = int(index)
                if not isinstance(index, bool):
                    if _active_threads and any_torch_dispatch_mode_on_stack():
                        aten = get_install_context(jt).target_namespace.ops.aten
                        aten.fill_.Scalar(aten.select.int(weight, 0, index), 0)
                    else:
                        weight[index] = 0
                if was_trainable:
                    weight.start_grad()
                else:
                    weight.stop_grad()


class ConvTranspose1d(nn.Module):
    # Real 1D transpose-conv (SABL's side_aware_feature_extractor uses it),
    # implemented via conv_transpose2d with a unit height dim so it also
    # rides the cuDNN memory-efficient path.
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, output_padding=0, groups=1, bias=True,
                 dilation=1, padding_mode="zeros", device=None, dtype=None):
        super().__init__()
        if padding_mode != "zeros":
            raise ValueError(
                f'Only "zeros" padding mode is supported for {type(self).__name__}'
            )
        import math as _math
        import jittor as _jt2
        def single(value):
            return tuple(value) if isinstance(value, (tuple, list)) else (value,)

        init_dtype = _dtype_to_str(dtype) if dtype is not None else "float"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = tuple(int(v) for v in single(kernel_size))
        self.stride = tuple(int(v) for v in single(stride))
        self.padding = tuple(int(v) for v in single(padding))
        self.padding_mode = padding_mode
        self.output_padding = tuple(int(v) for v in single(output_padding))
        self.dilation = tuple(int(v) for v in single(dilation))
        self.groups = groups
        self.weight = _jt2.init.invariant_uniform(
            [in_channels, out_channels // groups, self.kernel_size[0]], dtype=init_dtype)
        if bias:
            fan = (in_channels // groups) * self.kernel_size[0]
            bound = 1.0 / _math.sqrt(fan) if fan > 0 else 0.0
            self.bias = _jt2.init.uniform([out_channels], init_dtype, -bound, bound)
        else:
            self.bias = None

    reset_parameters = _conv_reset_parameters

    def execute(self, x, output_size=None):
        import jittor as _jt2
        from jittor.nn.functional._amp import bias_for_compute_dtype
        from jittor.nn.functional.convolution_transpose import _compute_output_padding
        unbatched = x.dim() == 2
        if unbatched:
            x = x.unsqueeze(0)
        eff_op = (
            _compute_output_padding(
                x.shape[2:], output_size, self.stride, self.padding,
                self.kernel_size, 1, self.dilation,
            )[0]
            if output_size is not None
            else self.output_padding[0]
        )
        x2 = x.unsqueeze(2)                       # (N,Cin,1,L)
        w2 = self.weight.unsqueeze(2)             # (Cin,Cout/g,1,K)
        y = _jt2.nn.conv_transpose2d(
            x2, w2, None, (1, self.stride[0]), (0, self.padding[0]),
            (0, eff_op), self.groups, (1, self.dilation[0]))
        y = y.squeeze(2)                          # (N,Cout,Lout)
        if self.bias is not None:
            # The bias is added here rather than inside the fused conv, so it
            # needs the amp cast itself: a float32 bias would otherwise lift
            # the fp16 result back to float32. See
            # `jittor.nn.functional._amp`.
            y = y + bias_for_compute_dtype(y, self.bias).broadcast(y.shape, [0, 2])
        return y.squeeze(0) if unbatched else y


def _local_response_norm(input, size, alpha=1e-4, beta=0.75, k=1.0):
    from jittor._core.var import device_scope_like

    if input.ndim < 3:
        raise ValueError(f"local_response_norm expects at least 3 dimensions, got {input.ndim}")
    if not input.numel():
        return input
    if size <= 0:
        raise ValueError("local_response_norm size must be positive")
    with device_scope_like(input):
        if _dtype_to_str(input.dtype) == "float64":
            alpha, beta, k = (jt.array(value, dtype="float64") for value in (alpha, beta, k))
        # Treat channels as the pooling height and flatten all spatial axes
        # into independent columns. The explicit zeros count in the divisor.
        squared = (input * input).reshape(input.shape[0], 1, input.shape[1], -1)
        padded = jt.nn.pad(squared, (0, 0, size // 2, (size - 1) // 2))
        mean = jt.nn.avg_pool2d(padded, (size, 1), stride=1).reshape(input.shape)
        return input / ((mean * alpha + k) ** beta)


class LocalResponseNorm(nn.Module):
    def __init__(self, size, alpha=1e-4, beta=0.75, k=1.0):
        super().__init__()
        self.size = size
        self.alpha = alpha
        self.beta = beta
        self.k = k

    def execute(self, input):
        return _local_response_norm(input, self.size, self.alpha, self.beta, self.k)

    def extra_repr(self):
        return f"{self.size}, alpha={self.alpha}, beta={self.beta}, k={self.k}"


class CrossMapLRN2d(nn.Module):
    """Cross-map 2D local response normalization matching ``torch.nn.CrossMapLRN2d``."""

    def __init__(self, size, alpha=1e-4, beta=0.75, k=1):
        super().__init__()
        self.size = int(size)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.k = k

    def execute(self, input):
        if input.ndim != 4:
            raise ValueError(f"CrossMapLRN2d expects 4D input (N, C, H, W), got {input.ndim}D")
        from jittor._core.var import device_scope_like
        size = self.size
        alpha = self.alpha
        beta = self.beta
        k = float(self.k)

        class _CrossMapLRN2dFn(jt.Function):
            def execute(self, x):
                with device_scope_like(x, prefer_reference=True):
                    channels = int(x.shape[1])
                    if channels == 0:
                        self.x = x
                        self.scale = jt.empty_like(x)
                        self.out = x.clone()
                        return self.out
                    sq = x * x
                    pre_pad = int((size - 1) / 2 + 1)
                    pre_pad_crop = min(pre_pad, channels)
                    cur = sq[:, 0:1, :, :]
                    for c in range(1, pre_pad_crop):
                        cur = cur + sq[:, c:c + 1, :, :]
                    slices = [cur]
                    for c in range(1, channels):
                        if c < channels - pre_pad + 1:
                            cur = cur + sq[:, c + pre_pad - 1:c + pre_pad, :, :]
                        if c > pre_pad:
                            cur = cur - sq[:, c - pre_pad:c - pre_pad + 1, :, :]
                        slices.append(cur)
                    window_sum = jt.concat(slices, dim=1) if len(slices) > 1 else slices[0]
                    scale = window_sum * (alpha / size) + k
                    out = x * (scale ** (-beta))
                self.x = x
                self.scale = scale
                self.out = out
                return out

            def grad(self, grad_output):
                with device_scope_like(grad_output, prefer_reference=True):
                    x = self.x
                    scale = self.scale
                    out = self.out
                    channels = int(x.shape[1])
                    if channels == 0:
                        return grad_output.clone()
                    ratio = grad_output * out / scale
                    inv_pre_pad = int(size - (size - 1) / 2)
                    pad_left = inv_pre_pad - 1
                    pad_right = size - inv_pre_pad
                    parts = []
                    if pad_left > 0:
                        parts.append(jt.zeros((x.shape[0], pad_left, x.shape[2], x.shape[3]), dtype=ratio.dtype))
                    parts.append(ratio)
                    if pad_right > 0:
                        parts.append(jt.zeros((x.shape[0], pad_right, x.shape[2], x.shape[3]), dtype=ratio.dtype))
                    padded = jt.concat(parts, dim=1) if len(parts) > 1 else parts[0]
                    base_grad = grad_output * (scale ** (-beta))
                    cache_ratio = 2.0 * alpha * beta / size
                    accum = jt.zeros((x.shape[0], 1, x.shape[2], x.shape[3]), dtype=ratio.dtype)
                    for c in range(size - 1):
                        accum = accum + padded[:, c:c + 1, :, :]
                    grad_slices = []
                    for c in range(channels):
                        accum = accum + padded[:, c + size - 1:c + size, :, :]
                        grad_slices.append(
                            base_grad[:, c:c + 1, :, :] - cache_ratio * x[:, c:c + 1, :, :] * accum
                        )
                        accum = accum - padded[:, c:c + 1, :, :]
                    return jt.concat(grad_slices, dim=1) if len(grad_slices) > 1 else grad_slices[0]

        return _CrossMapLRN2dFn.apply(input)

    def extra_repr(self):
        return f"{self.size}, alpha={self.alpha}, beta={self.beta}, k={self.k}"


class PairwiseDistance(nn.Module):
    """Computes the pairwise distance between input vectors (``torch.nn.PairwiseDistance``)."""

    def __init__(self, p=2.0, eps=1e-6, keepdim=False):
        super().__init__()
        self.norm = float(p)
        self.eps = float(eps)
        self.keepdim = bool(keepdim)

    def execute(self, x1, x2):
        F = get_install_context(jt).target_namespace.nn.functional
        return F.pairwise_distance(x1, x2, self.norm, self.eps, self.keepdim)


_ALPHA_DROPOUT_ALPHA = -1.7580993408473766


def _dropout_probability(p, *, initializing=False):
    if p < 0.0 or p > 1.0:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    # Modules accept NaN at construction. The operator rejects it even in eval.
    if not initializing and _math.isnan(p):
        raise RuntimeError(f"dropout probability has to be between 0 and 1, but got {p}")
    return float(p)


def _dropout_init(self, p=0.5, inplace=False):
    nn.Module.__init__(self)
    _dropout_probability(p, initializing=True)
    self.p, self.inplace = p, inplace
_dropout_init.__name__, _dropout_init.__qualname__ = "__init__", "_DropoutNd.__init__"


def _check_dropout_input(input, p, training, inplace):
    if not isinstance(training, bool):
        raise TypeError("dropout(): argument 'train' must be bool")
    if not training or p == 0.0 or input.numel() == 0:
        return False
    if p < 1.0 and not input.is_floating_point():
        raise RuntimeError(f"result type Float can't be cast to the desired output type {input.dtype}")
    if inplace:
        from .functional import _check_inplace_trainable
        _check_inplace_trainable(input)
    return True


def _alpha_dropout_fn(input, p=0.5, training=False, inplace=False):
    from jittor._core.var import device_scope_like
    p, inplace = _dropout_probability(p), bool(inplace)
    if not _check_dropout_input(input, p, training, inplace):
        return input
    target = get_install_context(jt).target_namespace
    if p == 1.0:
        with device_scope_like(input):
            out = (input * jt.array(0.0, dtype=input.dtype)).cast(input.dtype)
        if inplace:
            from ..tensor.method_api import _ip
            return _ip(input, out, preserve_storage=True)
        return out
    keep_prob = 1.0 - p
    alpha = _ALPHA_DROPOUT_ALPHA
    a = _math.pow(keep_prob + alpha * alpha * keep_prob * (1.0 - keep_prob), -0.5)
    b = -a * (1.0 - keep_prob) * alpha
    with device_scope_like(input):
        with jt.no_grad():
            noise = target.rand(tuple(input.shape), dtype=target.float32, device=input.device) < keep_prob
        dtype = _dtype_to_str(input.dtype)
        alpha_v = jt.array(alpha, dtype=dtype)
        src = input
        if inplace:
            recv = input._inplace_view_receiver()
            if recv is not None:
                src = recv
        out = jt.where(noise, src, alpha_v) * a + b
        if _dtype_to_str(out.dtype) != dtype:
            out = out.cast(dtype)
    if inplace:
        from ..tensor.method_api import _ip
        return _ip(input, out, preserve_storage=True)
    return out


class AlphaDropout(nn.Dropout):
    """Applies Alpha Dropout over the input (``torch.nn.AlphaDropout``)."""

    __init__ = _dropout_init

    def execute(self, input):
        return _alpha_dropout_fn(input, self.p, self.is_training(), self.inplace)

    def extra_repr(self):
        return f"p={self.p}, inplace={self.inplace}"


def _channel_dropout(input, p, training, inplace, dims):
    from jittor._core.var import device_scope_like
    from .functional import _activation_result, _inplace_view_src

    p, inplace = _dropout_probability(p), bool(inplace)
    rank = input.ndim
    if dims == 1 and rank not in (2, 3):
        raise RuntimeError(f"dropout1d: Expected 2D or 3D input, but received a {rank}D input")
    if dims == 2 and rank == 3:
        warnings.warn("dropout2d: Treating 3D input as (N, C, L). Use dropout1d for this behavior.",
                      UserWarning, stacklevel=3)
    elif rank not in (dims + 1, dims + 2):
        warnings.warn(f"dropout{dims}d: Received a {rank}-D input, which is deprecated.",
                      UserWarning, stacklevel=3)
    # dropout2d always interprets the first two axes as (N, C), including
    # its historical 3D overload. The other operators add a singleton batch.
    batched = dims == 2 or rank == dims + 2
    if not _check_dropout_input(input, p, training, inplace):
        return input if batched or inplace else input.unsqueeze(0).squeeze(0)
    axes = 2 if batched else 1
    if rank < axes:
        raise RuntimeError("Feature dropout requires at least 2 dimensions in the input")
    src = _inplace_view_src(input, inplace)
    with device_scope_like(input):
        if p == 1.0:
            out = src * 0
        else:
            target = get_install_context(jt).target_namespace
            shape = tuple(input.shape[:axes]) + (1,) * (rank - axes)
            with jt.no_grad():
                mask = target.rand(shape, dtype=target.float32, device=input.device) >= p
                scale = (mask.cast(input.dtype) * (1.0 / (1.0 - p))).cast(input.dtype)
            out = src * scale
        return _activation_result(input, out.cast(input.dtype), inplace)


def _dropout1d_fn(input, p=0.5, training=True, inplace=False):
    return _channel_dropout(input, p, training, inplace, 1)


def _dropout2d_fn(input, p=0.5, training=True, inplace=False):
    return _channel_dropout(input, p, training, inplace, 2)


def _dropout3d_fn(input, p=0.5, training=True, inplace=False):
    return _channel_dropout(input, p, training, inplace, 3)


class Dropout1d(nn.Dropout):
    """Randomly zero out entire 1D channels (``torch.nn.Dropout1d``)."""

    _torch_inplace_patched = True

    __init__ = _dropout_init

    def execute(self, input):
        return _dropout1d_fn(input, self.p, self.is_training(), self.inplace)

    def extra_repr(self):
        return f"p={self.p}, inplace={self.inplace}"


class LogSigmoid(nn.Module):
    def __init__(self): super().__init__()
    def execute(self, input):
        from .functional import _api_F_logsigmoid
        return _api_F_logsigmoid(input)


class Dropout3d(nn.Dropout):
    """Randomly zero out entire 3D channels (``torch.nn.Dropout3d``)."""

    _torch_inplace_patched = True

    __init__ = _dropout_init

    def execute(self, input):
        return _dropout3d_fn(input, self.p, self.is_training(), self.inplace)

    def extra_repr(self):
        return f"p={self.p}, inplace={self.inplace}"


class ReplicationPad1d(nn.Module):
    """Pads the input tensor using replication of the input boundary (``torch.nn.ReplicationPad1d``)."""

    def __init__(self, padding):
        super().__init__()
        if isinstance(padding, int):
            self.padding = (padding, padding)
        elif isinstance(padding, (tuple, list)) and len(padding) == 2:
            self.padding = (int(padding[0]), int(padding[1]))
        else:
            raise TypeError(f"ReplicationPad1d padding must be an int or 2-tuple, got {padding!r}")

    def execute(self, input):
        if input.ndim not in (2, 3):
            raise RuntimeError(
                f"Expected 2D or 3D input to ReplicationPad1d, but got {input.ndim}D"
            )
        pl, pr = self.padding
        L = int(input.shape[-1])
        out_len = L + pl + pr
        if out_len <= 0:
            raise RuntimeError(
                f"Output size ({out_len}) is too small for ReplicationPad1d with input length {L} and padding {self.padding}"
            )
        r = pl + L - 1
        d = input.ndim - 1
        out_shape = list(input.shape[:-1]) + [out_len]
        dims = [f"i{k}" for k in range(d)] + [
            f"i{d} < ({pl}) ? 0 : (i{d} > ({r}) ? {L - 1} : (i{d} - ({pl})))"
        ]
        return input.reindex(out_shape, dims)

    def extra_repr(self):
        return f"{self.padding}"


def _slice_batch_item(obj, idx, batch_dim):
    if isinstance(obj, jt.Var):
        sl = [slice(None)] * obj.ndim
        sl[batch_dim] = slice(idx, idx + 1)
        return obj[tuple(sl)]
    if isinstance(obj, tuple):
        return tuple(_slice_batch_item(x, idx, batch_dim) for x in obj)
    if isinstance(obj, list):
        return [_slice_batch_item(x, idx, batch_dim) for x in obj]
    if isinstance(obj, dict):
        return {k: _slice_batch_item(v, idx, batch_dim) for k, v in obj.items()}
    return obj


def _concat_batch_outputs(items, batch_dim):
    first = items[0]
    if isinstance(first, jt.Var):
        return jt.concat(items, dim=batch_dim)
    if isinstance(first, tuple):
        return tuple(_concat_batch_outputs([it[i] for it in items], batch_dim) for i in range(len(first)))
    if isinstance(first, list):
        return [_concat_batch_outputs([it[i] for it in items], batch_dim) for i in range(len(first))]
    if isinstance(first, dict):
        return {k: _concat_batch_outputs([it[k] for it in items], batch_dim) for k in first}
    return first


def _call_for_per_sample_grads(module, batch_size=None, loss_reduction="sum", batch_first=True):
    """``torch.nn.utils._per_sample_grad.call_for_per_sample_grads``."""
    from ..compiler import _functional_call

    if not isinstance(module, nn.Module):
        raise TypeError(f"Expected module to be nn.Module, got {type(module).__name__}")
    if loss_reduction not in ("sum", "mean"):
        raise ValueError(f"Expected loss_reduction to be 'sum' or 'mean', got {loss_reduction!r}")
    batch_dim = 0 if batch_first else 1

    def _wrapper(*args, **kwargs):
        bsz = batch_size
        if bsz is None:
            for val in list(args) + list(kwargs.values()):
                if isinstance(val, jt.Var) and val.ndim > batch_dim:
                    bsz = int(val.shape[batch_dim])
                    break
        if bsz is None or bsz <= 0:
            raise ValueError("Unable to infer positive batch_size for call_for_per_sample_grads")

        named_params = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
        replicated = {}
        for name, param in named_params:
            rep = param.unsqueeze(0).repeat(bsz, *([1] * param.ndim))
            scale = float(bsz) if loss_reduction == "mean" else 1.0

            def _make_hook(target_param, factor):
                def _hook(grad):
                    target_param.grad_sample = grad * factor if factor != 1.0 else grad.clone()
                return _hook

            rep.register_hook(_make_hook(param, scale))
            replicated[name] = rep

        outputs = []
        for i in range(bsz):
            sample_params = {name: rep[i] for name, rep in replicated.items()}
            sample_args = tuple(_slice_batch_item(a, i, batch_dim) for a in args)
            sample_kwargs = {k: _slice_batch_item(v, i, batch_dim) for k, v in kwargs.items()}
            outputs.append(_functional_call(module, sample_params, sample_args, sample_kwargs))
        return _concat_batch_outputs(outputs, batch_dim)

    return _wrapper


def _rms_norm_portable_fp32(x, normalized_shape, weight, eps):
    """Shared ATen-parity RMSNorm fallback keeping statistics in FP32 under autocast."""
    import jittor as _jt2
    name = _dtype_to_str(x.dtype)
    wide = "float32" if name in ("float16", "bfloat16") else name
    ndn = len(normalized_shape)
    dims = tuple(range(x.ndim - ndn, x.ndim))
    with _jt2.flag_scope(amp_reg=_jt2.amp_flags.disabled):
        y = x if name == wide else x.cast(wide)
        v = (y ** 2).mean(dims, keepdims=True)
        y = y * _jt2.rsqrt(v + eps)
        if weight is not None:
            # Cast only when the parameter's dtype actually differs: `cast` is
            # dispatched with an explicit backend, and calling it on a parameter
            # that lives on another device than the activation (which the plain
            # binary op tolerates) turns a promotion into a hard failure.
            if _dtype_to_str(weight.dtype) != wide:
                weight = weight.cast(wide)
            y = y * weight
        return y if name == wide else y.cast(name)


def _dispatch_weightless_rms_norm(x, epsilon):
    op = ("nn.rms_norm.weightless.inference" if jt.flags.no_grad
          else "nn.rms_norm.weightless.training")
    return _try_dispatch(op, x, float(epsilon))


def _try_acl_rms_norm(x, normalized_shape, weight, eps):
    """Dispatch stock ``nn.RMSNorm`` / ``F.rms_norm`` to fused ACL RMSNorm."""
    if not (
        jt.compiler.has_acl
        and jt.flags.use_cuda
        and len(normalized_shape) == 1
        and isinstance(eps, _Real)
        and _math.isfinite(float(eps))
        and eps > 0
    ):
        return None
    name = _dtype_to_str(x.dtype)
    if name not in ("float16", "bfloat16", "float32"):
        return None
    width = int(normalized_shape[0])
    if width <= 0 or tuple(int(s) for s in x.shape[-1:]) != (width,):
        return None
    if name == "float16" and width < 16:
        return None
    from jittor._runtime.dispatch import dispatch_context
    tensors = (x,) if weight is None else (x, weight)
    if dispatch_context(tensors).backend != "acl":
        return None
    if weight is None:
        return _dispatch_weightless_rms_norm(x, eps)
    if tuple(int(s) for s in weight.shape) != (width,):
        return None
    w = weight
    w_name = _dtype_to_str(w.dtype)
    if not w._storage_is_contiguous():
        w = w.contiguous()
    if w_name != name:
        if name == "float32" and w_name in ("float16", "bfloat16"):
            # Tiny 1D weight cast preserves exact FP32 compute semantics.
            w = w.cast("float32")
        elif name in ("float16", "bfloat16") and w_name == "float32" and jt.flags.no_grad:
            # aclnnRmsNorm accepts (fp16/bf16 x, fp32 gamma) directly in inference.
            pass
        else:
            return None
    op_name = "nn.rms_norm.inference" if jt.flags.no_grad else "nn.rms_norm.training"
    return _try_dispatch(op_name, x, w, float(eps))


def _try_single_round_rms_norm(x, normalized_shape, weight, eps):
    """Fuse CUDA normalization over a trailing row (inference and training)."""
    name = _dtype_to_str(x.dtype)
    if len(normalized_shape) != 1 or tuple(x.shape[-1:]) != normalized_shape:
        return None
    if weight is None:
        # The ACL path below applies its own width and epsilon admission.
        if (not jt.compiler.has_acl and not _output_requires_grad_fn(x)
                and name in ("float16", "bfloat16", "float32")
                and (x._storage_is_contiguous() or name in ("float16", "bfloat16"))):
            return _try_dispatch("nn.rms_norm.weightless.inference", x, eps)
        return None
    wname = _dtype_to_str(weight.dtype)
    if (
        (wname != name and not (wname == "float32" and name in ("float16", "bfloat16")))
        or tuple(weight.shape) != normalized_shape
        or not weight._storage_is_contiguous()
    ):
        return None
    if not _output_requires_grad_fn(x, weight):
        if name not in ("float16", "bfloat16", "float32"):
            return None
        if not x._storage_is_contiguous():
            return _try_dispatch("nn.rms_norm.view.inference", x, weight, eps)
        return _try_dispatch("nn.rms_norm.single_round.inference", x, weight, eps)
    if (
        name in ("float32", "float16", "bfloat16")
        and isinstance(eps, _Real)
        and _math.isfinite(float(eps))
        and eps > 0
    ):
        return _try_dispatch("nn.rms_norm.single_round.training", x, weight, float(eps))
    return None


class RMSNorm(nn.Module):
    def __init__(self, normalized_shape, eps=None, elementwise_affine=True,
                 device=None, dtype=None):
        super().__init__()
        import jittor as _jt2
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.elementwise_affine = elementwise_affine
        self.eps = eps
        init_dtype = _dtype_to_str(dtype) if dtype is not None else "float32"
        self.weight = (_jt2.ones(self.normalized_shape, dtype=init_dtype)
                       if elementwise_affine else None)

    @jt.no_grad()
    def reset_parameters(self):
        from jittor._core.var import device_scope_like

        if isinstance(self.weight, jt.Var):
            torch_init = get_install_context(jt).target_namespace.nn.init
            with device_scope_like(self.weight):
                torch_init.ones_(self.weight)
    def execute(self, x):
        import jittor as _jt2
        # ATen accumulates the statistic in float32 for half and bfloat16 and
        # casts the result back, so bfloat16 in means bfloat16 out. Returning
        # the promoted dtype instead widened every model whose norms are
        # RMSNorm -- MiniMax-H3's block stack is bfloat16 throughout -- to
        # float32, which takes the matmuls off the tensor cores and the
        # attention off the flash backend. The reduction also covers all of
        # `normalized_shape`, not just the trailing dim.
        name = _dtype_to_str(x.dtype)
        wide = "float32" if name in ("float16", "bfloat16") else name
        eps = self.eps
        if eps is None:
            torch_ns = get_install_context(jt).target_namespace
            compute_dt = getattr(torch_ns, wide, x.dtype)
            eps = float(torch_ns.finfo(compute_dt).eps)
        fast = _try_single_round_rms_norm(x, self.normalized_shape, self.weight, eps)
        if fast is not None:
            return fast
        fast = _try_acl_rms_norm(x, self.normalized_shape, self.weight, eps)
        if fast is not None:
            return fast
        return _rms_norm_portable_fp32(x, self.normalized_shape, self.weight, eps)


def _act_fn(activation):
    _context = get_install_context(jt)
    nn = _context.target_namespace.nn
    if callable(activation):
        return activation
    return {"relu": nn.relu, "gelu": nn.gelu}.get(activation, nn.relu)


def _transformer_seq_len(x, batch_first):
    if x.ndim == 2:
        return int(x.shape[0])
    return int(x.shape[1] if batch_first else x.shape[0])


def _detect_is_causal_mask(mask, is_causal=None, size=None):
    make_causal = is_causal is True
    if is_causal is None and mask is not None and mask.ndim >= 2:
        sz = size if size is not None else int(mask.shape[-2])
        causal_comparison = Transformer.generate_square_subsequent_mask(
            sz, device=mask.device, dtype=mask.dtype
        )
        if tuple(int(s) for s in mask.shape) == tuple(int(s) for s in causal_comparison.shape):
            make_causal = bool((mask == causal_comparison).all())
        else:
            make_causal = False
    return make_causal


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", layer_norm_eps=1e-5, batch_first=False,
                 norm_first=False, bias=True, device=None, dtype=None):
        _context = get_install_context(jt)
        nn = _context.target_namespace.nn
        from jittor._core.dtypes import dtype_for_compute
        if dtype is not None:
            dtype_for_compute(dtype)
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                               batch_first=batch_first, bias=bias,
                                               **factory_kwargs)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm_first = norm_first
        self.activation = _act_fn(activation)

    def _sa(self, x, attn_mask, kpm, is_causal):
        return self.dropout1(self.self_attn(x, x, x, attn_mask=attn_mask, key_padding_mask=kpm,
                                            need_weights=False, is_causal=is_causal)[0])

    def _ff(self, x):
        return self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def execute(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        x = src
        if self.norm_first:
            x = x + self._sa(self.norm1(x), src_mask, src_key_padding_mask, is_causal)
            x = x + self._ff(self.norm2(x))
        else:
            x = self.norm1(x + self._sa(x, src_mask, src_key_padding_mask, is_causal))
            x = self.norm2(x + self._ff(x))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None, **kw):
        _context = get_install_context(jt)
        nn = _context.target_namespace.nn
        super().__init__()
        self.layers = nn.ModuleList([_copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def execute(self, src, mask=None, src_key_padding_mask=None, is_causal=None):
        batch_first = (
            getattr(getattr(self.layers[0], "self_attn", None), "batch_first", False)
            if len(self.layers) > 0 else False
        )
        is_causal = _detect_is_causal_mask(mask, is_causal, _transformer_seq_len(src, batch_first))
        out = src
        for layer in self.layers:
            out = layer(out, src_mask=mask, src_key_padding_mask=src_key_padding_mask,
                        is_causal=is_causal)
        if self.norm is not None:
            out = self.norm(out)
        return out


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", layer_norm_eps=1e-5, batch_first=False,
                 norm_first=False, bias=True, device=None, dtype=None):
        _context = get_install_context(jt)
        nn = _context.target_namespace.nn
        from jittor._core.dtypes import dtype_for_compute
        if dtype is not None:
            dtype_for_compute(dtype)
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                               batch_first=batch_first, bias=bias,
                                               **factory_kwargs)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout,
                                                    batch_first=batch_first, bias=bias,
                                                    **factory_kwargs)
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.norm3 = nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.norm_first = norm_first
        self.activation = _act_fn(activation)

    def _sa(self, x, m, kpm, ic):
        return self.dropout1(self.self_attn(x, x, x, attn_mask=m, key_padding_mask=kpm,
                                            need_weights=False, is_causal=ic)[0])

    def _ca(self, x, mem, m, kpm, ic):
        return self.dropout2(self.multihead_attn(x, mem, mem, attn_mask=m, key_padding_mask=kpm,
                                                 need_weights=False, is_causal=ic)[0])

    def _ff(self, x):
        return self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def execute(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_is_causal=False, memory_is_causal=False):
        x = tgt
        if self.norm_first:
            x = x + self._sa(self.norm1(x), tgt_mask, tgt_key_padding_mask, tgt_is_causal)
            x = x + self._ca(self.norm2(x), memory, memory_mask, memory_key_padding_mask, memory_is_causal)
            x = x + self._ff(self.norm3(x))
        else:
            x = self.norm1(x + self._sa(x, tgt_mask, tgt_key_padding_mask, tgt_is_causal))
            x = self.norm2(x + self._ca(x, memory, memory_mask, memory_key_padding_mask, memory_is_causal))
            x = self.norm3(x + self._ff(x))
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None, **kw):
        _context = get_install_context(jt)
        nn = _context.target_namespace.nn
        super().__init__()
        self.layers = nn.ModuleList([_copy2.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm

    def execute(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None,
                tgt_is_causal=None, memory_is_causal=False):
        batch_first = (
            getattr(getattr(self.layers[0], "self_attn", None), "batch_first", False)
            if len(self.layers) > 0 else False
        )
        tgt_is_causal = _detect_is_causal_mask(tgt_mask, tgt_is_causal, _transformer_seq_len(tgt, batch_first))
        out = tgt
        for layer in self.layers:
            out = layer(out, memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
                        tgt_key_padding_mask=tgt_key_padding_mask,
                        memory_key_padding_mask=memory_key_padding_mask,
                        tgt_is_causal=tgt_is_causal,
                        memory_is_causal=memory_is_causal)
        if self.norm is not None:
            out = self.norm(out)
        return out


class Transformer(nn.Module):
    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", custom_encoder=None, custom_decoder=None,
                 layer_norm_eps=1e-5, batch_first=False, norm_first=False,
                 bias=True, device=None, dtype=None):
        _context = get_install_context(jt)
        nn = _context.target_namespace.nn
        from jittor._core.dtypes import dtype_for_compute
        if dtype is not None:
            dtype_for_compute(dtype)
        super().__init__()
        factory_kwargs = {"device": device, "dtype": dtype}
        self.batch_first = batch_first
        self.d_model = d_model
        self.nhead = nhead
        if custom_encoder is not None:
            self.encoder = custom_encoder
        else:
            el = nn.TransformerEncoderLayer(
                d_model, nhead, dim_feedforward, dropout,
                activation, layer_norm_eps, batch_first, norm_first, bias,
                **factory_kwargs)
            self.encoder = nn.TransformerEncoder(
                el, num_encoder_layers,
                nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs))
        if custom_decoder is not None:
            self.decoder = custom_decoder
        else:
            dl = nn.TransformerDecoderLayer(
                d_model, nhead, dim_feedforward, dropout,
                activation, layer_norm_eps, batch_first, norm_first, bias,
                **factory_kwargs)
            self.decoder = nn.TransformerDecoder(
                dl, num_decoder_layers,
                nn.LayerNorm(d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs))

    def execute(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None,
                src_key_padding_mask=None, tgt_key_padding_mask=None,
                memory_key_padding_mask=None, src_is_causal=None,
                tgt_is_causal=None, memory_is_causal=False):
        memory = self.encoder(
            src, mask=src_mask, src_key_padding_mask=src_key_padding_mask,
            is_causal=src_is_causal)
        return self.decoder(
            tgt, memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
            memory_key_padding_mask=memory_key_padding_mask,
            tgt_is_causal=tgt_is_causal,
            memory_is_causal=memory_is_causal)

    @staticmethod
    def generate_square_subsequent_mask(sz, device=None, dtype=None):
        # upper-triangular -inf mask (additive), like torch
        target = get_install_context(jt).target_namespace
        dt = dtype if dtype is not None else target.get_default_dtype()
        return target.triu(
            target.full((sz, sz), float("-inf"), dtype=dt, device=device),
            diagonal=1,
        )


class _Reduction:
    @staticmethod
    def get_enum(reduction):
        return {"none": 0, "mean": 1, "elementwise_mean": 1,
                "sum": 2}.get(reduction, 1)
    @staticmethod
    def legacy_get_string(size_average, reduce, emit_warning=True):
        sa = True if size_average is None else size_average
        rd = True if reduce is None else reduce
        if not rd:
            return "none"
        return "mean" if sa else "sum"


def _adaptive_max_pool2d(input, output_size, return_indices=False):
    if isinstance(output_size, int):
        out_size = (output_size, output_size)
    else:
        out_size = tuple(output_size)
    if any(int(v) == 0 for v in out_size):
        shape = tuple(int(v) for v in input.shape[:-2]) + tuple(int(v) for v in out_size)
        empty = jt.zeros(shape, dtype=input.dtype)
        if input.requires_grad:
            empty = empty + input.sum() * 0
        return (empty, jt.zeros(shape, dtype="int64")) if return_indices else empty
    _context = get_install_context(jt)
    nn = _context.target_namespace.nn
    return nn.AdaptiveMaxPool2d(output_size, return_indices=return_indices)(input)


@_fx_wrap
def _linear(input, weight, bias=None):
    _context = get_install_context(jt)
    target = _context.target_namespace
    tensor_type = _context.state["Var"]
    param_type = _context.state.get("Parameter")
    if ((_active_threads and any_torch_dispatch_mode_on_stack())
            or type(weight) not in (jt.Var, tensor_type, param_type)
            or type(input) not in (jt.Var, tensor_type, param_type)
            or (bias is not None and type(bias) not in (jt.Var, tensor_type, param_type))):
        from ...wrapper_subclass import dispatch_subclass_op
        lin_args = (input, weight) if bias is None else (input, weight, bias)
        handled, res = dispatch_subclass_op(
            target.nn.functional.linear,
            target.ops.aten.linear.default,
            lin_args,
            {},
        )
        if handled:
            return res
    _jt_linear = _context.state["nn_extra_native"]['_jt_linear']
    if hasattr(weight, "ndim") and weight.ndim == 1:
        out = (input * weight).sum(-1)
        return out if bias is None else out + bias
    from jittor._core.hooks import _LegacyLinearAddmm, _legacy_bwd_hook_active
    if (
        _legacy_bwd_hook_active.get()
        and getattr(input, "ndim", 0) == 2
        and getattr(weight, "ndim", 0) == 2
    ):
        wt = weight.transpose(0, 1)
        if bias is not None:
            return _LegacyLinearAddmm()(bias, input, wt)
        return jt.matmul(input, wt)
    return _jt_linear(input, weight, bias)


def _upsample_bilinear(input, size=None, scale_factor=None):
    _context = get_install_context(jt)
    F = _context.target_namespace.nn.functional
    return F.interpolate(input, size=size, scale_factor=scale_factor,
                         mode="bilinear", align_corners=True)


def _upsample(input, size=None, scale_factor=None, mode="nearest",
              align_corners=None):
    _context = get_install_context(jt)
    F = _context.target_namespace.nn.functional
    return F.interpolate(input, size=size, scale_factor=scale_factor,
                         mode=mode, align_corners=align_corners)


def _init_conv2d_parameters(self, bias, device, dtype):
    owner = getattr(type(self), "_nn_frontend_owner", None)
    default_reg = getattr(owner, "default_register_parameter", None)
    custom_reg = default_reg is not None and (
        "register_parameter" in vars(self)
        or getattr(type(self), "register_parameter", None) is not default_reg
    )
    if not ((_active_threads and any_torch_dispatch_mode_on_stack()) or custom_reg):
        return jt.nn.Conv2d._init_conv2d_parameters(self, bias, device, dtype)
    from ...frontend import tensor_frontend
    target = get_install_context(jt).target_namespace
    shape = (self.out_channels, self.in_channels // self.groups, *self.kernel_size)
    with tensor_frontend(target.Tensor, device=device):
        weight = target.nn.Parameter(target.empty(shape, device=device, dtype=dtype))
        bias_param = (target.nn.Parameter(target.empty(
            (self.out_channels,), device=device, dtype=dtype)) if bias else None)
        if custom_reg:
            prev = vars(self).pop("_native_parameter_construction", None)
            try:
                self.weight = weight
                if bias:
                    self.bias = bias_param
                else:
                    self.register_parameter("bias", None)
                vars(self)["_torch_custom_params_registered"] = True
                self.reset_parameters()
            finally:
                if prev is not None:
                    object.__setattr__(self, "_native_parameter_construction", prev)
        else:
            self.weight = weight
            self.bias = bias_param
            self.reset_parameters()


def linear_init(self, in_features, out_features, bias=True,
                device=None, dtype=None):
    from ...frontend import tensor_frontend
    target = get_install_context(jt).target_namespace
    target.nn.Module.__init__(self)
    # Allocate first, then run the public reset hook, matching Torch so
    # meta contexts and deferred-initialization subclasses work directly.
    with tensor_frontend(target.Tensor, device=device):
        self.in_features = in_features
        self.out_features = out_features
        self.weight = target.nn.Parameter(target.empty(
            (out_features, in_features), device=device, dtype=dtype))
        self.bias = (target.nn.Parameter(target.empty(
            (out_features,), device=device, dtype=dtype)) if bias else None)
        self.reset_parameters()


def embedding_execute(self, x):
    dispatch = getattr(self.weight, "_jt_op_dispatch", None) or getattr(x, "_jt_op_dispatch", None)
    if dispatch is not None:
        return dispatch(
            "embedding", self.weight, x, self.padding_idx, self.max_norm,
            self.norm_type, self.scale_grad_by_freq, self.sparse,
        )
    plain = self._plain_tensor_types
    pad = self.padding_idx
    if ((_active_threads and any_torch_dispatch_mode_on_stack()) or self.sparse
            or type(x) not in plain or type(self.weight) not in plain
            or (pad is not None and (type(pad) is not int or not 0 <= pad < self.num_embeddings))):
        target = get_install_context(jt).target_namespace
        return target.nn.functional.embedding(
            x, self.weight, pad, self.max_norm,
            self.norm_type, self.scale_grad_by_freq, self.sparse,
        )
    return jt.nn.embedding(
        x, self.weight, pad, self.max_norm,
        self.norm_type, self.scale_grad_by_freq, self.sparse,
    )


def embedding_bag_execute(self, input, offsets=None, per_sample_weights=None):
    plain = self._plain_tensor_types
    if ((_active_threads and any_torch_dispatch_mode_on_stack()) or self.sparse
            or type(input) not in plain or type(self.weight) not in plain
            or type(offsets) not in plain or type(per_sample_weights) not in plain):
        target = get_install_context(jt).target_namespace
        return target.nn.functional.embedding_bag(
            input, self.weight, offsets, self.max_norm, self.norm_type,
            self.scale_grad_by_freq, self.mode, self.sparse,
            per_sample_weights, self.include_last_offset, self.padding_idx,
        )
    return jt.nn.embedding_bag(
        input, self.weight, offsets, self.mode, per_sample_weights,
        include_last_offset=self.include_last_offset,
        padding_idx=self.padding_idx, max_norm=self.max_norm,
        norm_type=self.norm_type, scale_grad_by_freq=self.scale_grad_by_freq,
        sparse=self.sparse,
    )


def embedding_from_pretrained(cls, embeddings, freeze=True, padding_idx=None,
                             max_norm=None, norm_type=2.0,
                             scale_grad_by_freq=False, sparse=False):
    # Torch wraps the supplied storage in a Parameter. Native Jittor's
    # convenience constructor clones it, which breaks this public alias.
    assert embeddings.ndim == 2, "Embeddings parameter is expected to be 2-dimensional"
    rows, cols = embeddings.shape
    return cls(rows, cols, _weight=embeddings, _freeze=freeze,
               padding_idx=padding_idx, max_norm=max_norm, norm_type=norm_type,
               scale_grad_by_freq=scale_grad_by_freq, sparse=sparse)


def embedding_init(self, num_embeddings, embedding_dim, padding_idx=None,
                   max_norm=None, norm_type=2.0,
                   scale_grad_by_freq=False, sparse=False,
                   _weight=None, _freeze=False, device=None, dtype=None):
    from jittor._core.var import device_scope_like

    _context = get_install_context(jt)
    _torch_target = _context.target_namespace
    if padding_idx is not None:
        from .functional import _normalize_padding_idx
        padding_idx = _normalize_padding_idx(padding_idx, num_embeddings)
    native_embedding_init = _context.state["nn_extra_native"]['native_embedding_init']
    needs_initialization = _weight is None
    if dtype is not None:
        target_dtype = dtype
    elif not needs_initialization and isinstance(_weight, jt.Var):
        target_dtype = _weight.dtype
    else:
        target_dtype = _torch_target.get_default_dtype()
    if needs_initialization:
        # The Torch constructor dispatches initialization through the module
        # hook once the weight exists. A subclass can defer the initialization.
        _weight = _torch_target.empty(
            (num_embeddings, embedding_dim), dtype=dtype,
            device=device, requires_grad=not _freeze,
        )
    from ...frontend import tensor_frontend
    with tensor_frontend(_torch_target.Tensor, device=device):
        _weight = _torch_target.nn.Parameter(_weight, requires_grad=not _freeze)
        # A tensor padding index is configuration, not a native parameter.
        # Assign it after the native constructor's parameter adoption step.
        native_embedding_init(
            self, num_embeddings, embedding_dim, None,
            _dtype_to_str(target_dtype), max_norm, norm_type,
            scale_grad_by_freq, sparse, _weight, _freeze, device,
        )
    self.padding_idx = padding_idx
    if device is not None or dtype is not None or needs_initialization:
        self.to(device=device, dtype=target_dtype)
    if not needs_initialization:
        self.weight = _torch_target.nn.Parameter(self.weight, requires_grad=not _freeze)
    if needs_initialization:
        owner = getattr(type(self), "_nn_frontend_owner", None)
        default_reg = getattr(owner, "default_register_parameter", None)
        if default_reg is not None and (
            "register_parameter" in vars(self)
            or getattr(type(self), "register_parameter", None) is not default_reg
        ):
            self.register_parameter("weight", self.weight)
        with device_scope_like(self.weight), tensor_frontend(
                _torch_target.Tensor, like=self.weight, default_placement=False):
            self.reset_parameters()


class CosineSimilarity(nn.Module):
    """Cosine similarity module matching ``torch.nn.CosineSimilarity``."""

    def __init__(self, dim=1, eps=1e-8):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)

    def execute(self, x1, x2):
        from ..numerical.linalg import cosine_similarity
        return cosine_similarity(x1, x2, dim=self.dim, eps=self.eps)


class Unflatten(nn.Module):
    """Expand one dimension into multiple dimensions, matching ``torch.nn.Unflatten``."""

    def __init__(self, dim, unflattened_size):
        super().__init__()
        if not isinstance(dim, int):
            raise TypeError("dim must be an integer")
        if not isinstance(unflattened_size, (tuple, list)):
            raise TypeError("unflattened_size must be a tuple or list of ints")
        self.dim = dim
        self.unflattened_size = tuple(int(s) for s in unflattened_size)

    def execute(self, input):
        return input.unflatten(self.dim, self.unflattened_size)


def _channel_shuffle_fn(input, groups):
    if isinstance(groups, bool):
        raise TypeError("channel_shuffle(): argument 'groups' (position 2) must be int, not bool")
    try:
        groups = operator.index(groups)
    except TypeError:
        raise TypeError("channel_shuffle(): argument 'groups' (position 2) must be int") from None
    if groups <= 0:
        raise ValueError(f"Number of groups to divide channels in must be positive, got {groups}")
    if input.ndim < 3:
        raise RuntimeError(f"channel_shuffle expects input with at least 3 dimensions, got {input.ndim}D")
    n, c = int(input.shape[0]), int(input.shape[1])
    if c % groups != 0:
        raise ValueError(f"Number of channels ({c}) must be divisible by groups ({groups})")
    spatial = tuple(int(s) for s in input.shape[2:])
    x = input.reshape((n, groups, c // groups) + spatial)
    x = x.transpose(1, 2).contiguous()
    return x.reshape((n, c) + spatial)


class ChannelShuffle(nn.Module):
    """Divide channels into groups and transpose, matching ``torch.nn.ChannelShuffle``."""

    def __init__(self, groups):
        super().__init__()
        if isinstance(groups, bool):
            raise TypeError("ChannelShuffle(): argument 'groups' must be int, not bool")
        try:
            self.groups = operator.index(groups)
        except TypeError:
            raise TypeError("ChannelShuffle(): argument 'groups' must be int") from None

    def execute(self, input):
        return _channel_shuffle_fn(input, self.groups)


class Softmin(nn.Module):
    """Applies Softmin along ``dim``, matching ``torch.nn.Softmin``."""

    def __init__(self, dim=None):
        super().__init__()
        self.dim = dim

    def execute(self, input):
        target = get_install_context(jt).target_namespace
        return target.nn.functional.softmin(input, dim=self.dim)


class Softmax2d(nn.Module):
    """Applies Softmax over channels for 3-D/4-D spatial inputs, matching ``torch.nn.Softmax2d``."""

    def __init__(self):
        super().__init__()

    def execute(self, input):
        if input.ndim not in (3, 4):
            raise RuntimeError(f"Softmax2d expects 3D or 4D input, got {input.ndim}D")
        target = get_install_context(jt).target_namespace
        return target.nn.functional.softmax(input, dim=-3)


def _adaptive_max_pool1d_fn(input, output_size, return_indices=False):
    if isinstance(output_size, (tuple, list)):
        if len(output_size) != 1:
            raise ValueError(f"adaptive_max_pool1d expects a single output size, got {output_size}")
        out_l = int(output_size[0])
    else:
        out_l = int(output_size)
    if input.ndim == 2:
        x4 = input.unsqueeze(0).unsqueeze(2)
        res = nn.AdaptiveMaxPool2d((1, out_l), return_indices=return_indices)(x4)
        if return_indices:
            val, idx = res
            return val.squeeze(2).squeeze(0), idx.squeeze(2).squeeze(0).cast("int64")
        return res.squeeze(2).squeeze(0)
    if input.ndim == 3:
        x4 = input.unsqueeze(2)
        res = nn.AdaptiveMaxPool2d((1, out_l), return_indices=return_indices)(x4)
        if return_indices:
            val, idx = res
            return val.squeeze(2), idx.squeeze(2).cast("int64")
        return res.squeeze(2)
    raise RuntimeError(f"adaptive_max_pool1d expects 2D or 3D input, got {input.ndim}D")


class AdaptiveMaxPool1d(nn.Module):
    """1-D adaptive max pooling matching ``torch.nn.AdaptiveMaxPool1d``."""

    def __init__(self, output_size, return_indices=False):
        super().__init__()
        self.output_size = output_size
        self.return_indices = bool(return_indices)

    def execute(self, input):
        return _adaptive_max_pool1d_fn(input, self.output_size, self.return_indices)


def _adaptive_avg_pool1d_fn(input, output_size):
    """1-D adaptive average pooling matching ``torch.nn.functional.adaptive_avg_pool1d``."""
    from jittor._core.var import device_scope_like
    if isinstance(output_size, (tuple, list)):
        if len(output_size) != 1:
            raise ValueError(f"adaptive_avg_pool1d expects a single output size, got {output_size}")
        out_l = int(output_size[0])
    else:
        out_l = int(output_size)
    with device_scope_like(input):
        if out_l == 0:
            shape = tuple(int(v) for v in input.shape[:-1]) + (0,)
            empty = jt.zeros(shape, dtype=input.dtype)
            return empty + input.sum() * 0 if input.requires_grad else empty
        if input.ndim == 2:
            x4 = input.unsqueeze(0).unsqueeze(2)
            return nn.AdaptiveAvgPool2d((1, out_l))(x4).squeeze(2).squeeze(0)
        if input.ndim == 3:
            x4 = input.unsqueeze(2)
            return nn.AdaptiveAvgPool2d((1, out_l))(x4).squeeze(2)
    raise RuntimeError(f"adaptive_avg_pool1d expects 2D or 3D input, got {input.ndim}D")


def _norm_tuple(val, ndim, name):
    if isinstance(val, (tuple, list)):
        if len(val) != ndim:
            raise ValueError(f"{name} must have length {ndim}, got {len(val)}")
        return tuple(val)
    return (val,) * ndim


def _fractional_starts_1d(in_size, out_size, k, u_col, device):
    """Compute Graham fractional pooling window starts of shape ``(N, C, out_size)``."""
    target = get_install_context(jt).target_namespace
    max_start = in_size - k
    if max_start < 0:
        raise RuntimeError(
            f"kernel size ({k}) cannot be larger than input spatial size ({in_size})"
        )
    if out_size == 1:
        return target.full((u_col.shape[0], u_col.shape[1], 1), max_start, dtype=target.int64, device=device)
    alpha = float(max_start) / float(out_size - 1)
    idx = target.arange(out_size, dtype=target.float64, device=device).reshape((1, 1, out_size))
    u = u_col.to(dtype=target.float64, device=device).unsqueeze(-1)
    starts = jt.floor((idx + u) * alpha) - jt.floor(u * alpha)
    starts = starts.cast("int64")
    starts = jt.clamp(starts, 0, max_start)
    if out_size > 1:
        last_mask = target.arange(out_size, dtype=target.int64, device=device).reshape((1, 1, out_size)) == (out_size - 1)
        starts = jt.where(last_mask, jt.full_like(starts, max_start), starts)
    return starts


def _fractional_max_pool_nd(input, ndim, kernel_size, output_size, output_ratio,
                            return_indices, random_samples):
    target = get_install_context(jt).target_namespace
    squeezed = False
    if input.ndim == ndim + 1:
        x = input.unsqueeze(0)
        squeezed = True
    elif input.ndim == ndim + 2:
        x = input
    else:
        raise RuntimeError(
            f"FractionalMaxPool{ndim}d expects {ndim + 1}D or {ndim + 2}D input, got {input.ndim}D"
        )
    n, c = int(x.shape[0]), int(x.shape[1])
    in_spatial = tuple(int(s) for s in x.shape[2:])
    ks = tuple(int(v) for v in _norm_tuple(kernel_size, ndim, "kernel_size"))
    if output_size is not None:
        out_spatial = tuple(int(v) for v in _norm_tuple(output_size, ndim, "output_size"))
    else:
        ratios = tuple(float(v) for v in _norm_tuple(output_ratio, ndim, "output_ratio"))
        out_spatial = tuple(int(s * r) for s, r in zip(in_spatial, ratios))
    for i, (ins, outs, k) in enumerate(zip(in_spatial, out_spatial, ks)):
        if outs <= 0 or outs + k - 1 > ins:
            raise RuntimeError(
                f"FractionalMaxPool{ndim}d invalid output_size={out_spatial} for input_size={in_spatial}, kernel_size={ks}"
            )
    if random_samples is None:
        samples = target.rand((n, c, ndim), dtype=target.float64, device=x.device)
    else:
        samples = random_samples.to(device=x.device)
        if samples.ndim == 2 and squeezed:
            samples = samples.unsqueeze(0)
    starts = [
        _fractional_starts_1d(in_spatial[i], out_spatial[i], ks[i], samples[:, :, i], x.device)
        for i in range(ndim)
    ]
    # Build flat spatial coordinates of shape (N, C, prod(out_spatial), prod(ks)).
    flat_idx = None
    stride = 1
    out_prod = 1
    k_prod = 1
    for s in out_spatial:
        out_prod *= s
    for k in ks:
        k_prod *= k
    for i in reversed(range(ndim)):
        k_off = target.arange(ks[i], dtype=target.int64, device=x.device)
        # coords_i: (N, C, out_i, k_i)
        coords_i = starts[i].unsqueeze(-1) + k_off.reshape((1, 1, 1, ks[i]))
        out_shape = [n, c] + [out_spatial[j] if j == i else 1 for j in range(ndim)]
        k_shape = [ks[j] if j == i else 1 for j in range(ndim)]
        term = coords_i.reshape(tuple(out_shape + k_shape)) * stride
        flat_idx = term if flat_idx is None else (flat_idx + term)
        stride *= in_spatial[i]
    flat_idx = flat_idx.broadcast((n, c) + out_spatial + ks).reshape((n, c, out_prod, k_prod))
    in_flat_len = 1
    for s in in_spatial:
        in_flat_len *= s
    x_flat = x.reshape((n, c, in_flat_len))
    gathered = jt.gather(x_flat, 2, flat_idx.reshape((n, c, out_prod * k_prod)))
    gathered = gathered.reshape((n, c, out_prod, k_prod))
    if return_indices:
        vals, rel_idx = gathered.max(dim=-1)
        abs_idx = jt.gather(flat_idx, 3, rel_idx.unsqueeze(-1)).squeeze(-1)
        out = vals.reshape((n, c) + out_spatial)
        indices = abs_idx.reshape((n, c) + out_spatial).cast("int64")
        if squeezed:
            return out.squeeze(0), indices.squeeze(0)
        return out, indices
    vals = gathered.amax(dim=-1)
    out = vals.reshape((n, c) + out_spatial)
    return out.squeeze(0) if squeezed else out


class FractionalMaxPool2d(nn.Module):
    """2-D fractional max pooling matching ``torch.nn.FractionalMaxPool2d``."""

    def __init__(self, kernel_size, output_size=None, output_ratio=None,
                 return_indices=False, _random_samples=None):
        super().__init__()
        if (output_size is None) == (output_ratio is None):
            raise ValueError("FractionalMaxPool2d requires specifying either output_size or output_ratio")
        self.kernel_size = _norm_tuple(kernel_size, 2, "kernel_size")
        self.output_size = _norm_tuple(output_size, 2, "output_size") if output_size is not None else None
        self.output_ratio = _norm_tuple(output_ratio, 2, "output_ratio") if output_ratio is not None else None
        if self.output_ratio is not None:
            for r in self.output_ratio:
                if not (0.0 < float(r) < 1.0):
                    raise ValueError(f"output_ratio must be in (0, 1), got {self.output_ratio}")
        self.return_indices = bool(return_indices)
        self._random_samples = _random_samples

    def execute(self, input):
        return _fractional_max_pool_nd(
            input, 2, self.kernel_size, self.output_size, self.output_ratio,
            self.return_indices, self._random_samples,
        )


class FractionalMaxPool3d(nn.Module):
    """3-D fractional max pooling matching ``torch.nn.FractionalMaxPool3d``."""

    def __init__(self, kernel_size, output_size=None, output_ratio=None,
                 return_indices=False, _random_samples=None):
        super().__init__()
        if (output_size is None) == (output_ratio is None):
            raise ValueError("FractionalMaxPool3d requires specifying either output_size or output_ratio")
        self.kernel_size = _norm_tuple(kernel_size, 3, "kernel_size")
        self.output_size = _norm_tuple(output_size, 3, "output_size") if output_size is not None else None
        self.output_ratio = _norm_tuple(output_ratio, 3, "output_ratio") if output_ratio is not None else None
        if self.output_ratio is not None:
            for r in self.output_ratio:
                if not (0.0 < float(r) < 1.0):
                    raise ValueError(f"output_ratio must be in (0, 1), got {self.output_ratio}")
        self.return_indices = bool(return_indices)
        self._random_samples = _random_samples

    def execute(self, input):
        return _fractional_max_pool_nd(
            input, 3, self.kernel_size, self.output_size, self.output_ratio,
            self.return_indices, self._random_samples,
        )


def _resolve_parallel_device(dev, target):
    if isinstance(dev, int):
        return target.device("cpu") if dev < 0 else target.device(f"cuda:{dev}")
    return target.device(dev)


def _is_namedtuple_instance(obj):
    return (
        isinstance(obj, tuple)
        and hasattr(type(obj), "_asdict")
        and hasattr(type(obj), "_fields")
    )


def _parallel_scatter(inputs, target_gpus, dim=0):
    """Scatter tensors across ``target_gpus`` along ``dim``."""
    target = get_install_context(jt).target_namespace
    devices = [_resolve_parallel_device(d, target) for d in target_gpus]

    def scatter_map(obj):
        if isinstance(obj, jt.Var):
            if not devices:
                raise RuntimeError("Expected at least one device to scatter to")
            for dev in devices:
                if dev.type == "cpu":
                    raise ValueError(f"Expected a non cpu device, but got: {dev}")
            if len(devices) == 1:
                return [obj.to(devices[0])]
            chunks = target.chunk(obj, len(devices), dim=dim)
            return [chunk.to(dev) for chunk, dev in zip(chunks, devices)]
        if _is_namedtuple_instance(obj):
            if len(obj) == 0:
                return [type(obj)() for _ in devices]
            return [type(obj)(*args) for args in zip(*map(scatter_map, obj))]
        if isinstance(obj, tuple) and len(obj) > 0:
            return list(zip(*map(scatter_map, obj)))
        if isinstance(obj, list) and len(obj) > 0:
            return [list(i) for i in zip(*map(scatter_map, obj))]
        if isinstance(obj, dict) and len(obj) > 0:
            return [type(obj)(i) for i in zip(*map(scatter_map, obj.items()))]
        return [obj for _ in devices]

    res = scatter_map(inputs)
    return res if isinstance(res, list) else list(res)


def _parallel_scatter_kwargs(inputs, kwargs, target_gpus, dim=0):
    scattered_in = _parallel_scatter(inputs, target_gpus, dim) if inputs else []
    scattered_kw = _parallel_scatter(kwargs, target_gpus, dim) if kwargs else []
    if len(scattered_in) < len(scattered_kw):
        scattered_in.extend(() for _ in range(len(scattered_kw) - len(scattered_in)))
    elif len(scattered_kw) < len(scattered_in):
        scattered_kw.extend({} for _ in range(len(scattered_in) - len(scattered_kw)))
    return tuple(scattered_in), tuple(scattered_kw)


def _parallel_gather(outputs, target_device, dim=0):
    """Gather scattered tensors onto ``target_device`` along ``dim``."""
    import warnings as _warnings_sg
    target = get_install_context(jt).target_namespace
    dev = _resolve_parallel_device(target_device, target)

    def gather_map(items):
        out = items[0]
        if isinstance(out, jt.Var):
            if any(getattr(o, "device", None) is not None and o.device.type == "cpu" for o in items):
                raise AssertionError("Gather function not implemented for CPU tensors")
            moved = [o.to(dev) for o in items]
            if dim == 0 and all(o.ndim == 0 for o in moved):
                _warnings_sg.warn(
                    "Was asked to gather along dimension 0, but all input tensors "
                    "were scalars; will instead unsqueeze and return a vector.",
                    UserWarning,
                )
                return target.stack(moved, dim=0)
            return target.cat(moved, dim=dim)
        if out is None:
            return None
        if isinstance(out, dict):
            if not all(len(out) == len(d) for d in items):
                raise ValueError("All dicts must have the same number of keys")
            return type(out)((k, gather_map([d[k] for d in items])) for k in out)
        if _is_namedtuple_instance(out):
            return type(out)._make(map(gather_map, zip(*items)))
        if isinstance(out, (tuple, list)):
            return type(out)(map(gather_map, zip(*items)))
        return items

    return gather_map(outputs)


def _conv_nd_input_grad(ndim, input_size, weight, grad_output,
                        stride=1, padding=0, dilation=1, groups=1):
    target = get_install_context(jt).target_namespace
    stride_t = tuple(int(v) for v in _norm_tuple(stride, ndim, "stride"))
    padding_t = tuple(int(v) for v in _norm_tuple(padding, ndim, "padding"))
    dilation_t = tuple(int(v) for v in _norm_tuple(dilation, ndim, "dilation"))
    conv_fn = getattr(target.nn.functional, f"conv{ndim}d")
    with target.enable_grad():
        x = target.zeros(
            tuple(int(s) for s in input_size),
            dtype=grad_output.dtype,
            device=grad_output.device,
            requires_grad=True,
        )
        y = conv_fn(
            x, weight.detach(), None,
            stride=stride_t, padding=padding_t, dilation=dilation_t, groups=groups,
        )
        if tuple(int(s) for s in y.shape) != tuple(int(s) for s in grad_output.shape):
            raise ValueError(
                f"invalid input_size {tuple(input_size)} for grad_output {tuple(grad_output.shape)}"
            )
        loss = (y * grad_output.detach()).sum()
        (grad_x,) = target.autograd.grad(loss, (x,))
    return grad_x


def _conv_nd_weight_grad(ndim, input, weight_size, grad_output,
                         stride=1, padding=0, dilation=1, groups=1):
    target = get_install_context(jt).target_namespace
    stride_t = tuple(int(v) for v in _norm_tuple(stride, ndim, "stride"))
    padding_t = tuple(int(v) for v in _norm_tuple(padding, ndim, "padding"))
    dilation_t = tuple(int(v) for v in _norm_tuple(dilation, ndim, "dilation"))
    conv_fn = getattr(target.nn.functional, f"conv{ndim}d")
    with target.enable_grad():
        w = target.zeros(
            tuple(int(s) for s in weight_size),
            dtype=input.dtype,
            device=input.device,
            requires_grad=True,
        )
        y = conv_fn(
            input.detach(), w, None,
            stride=stride_t, padding=padding_t, dilation=dilation_t, groups=groups,
        )
        loss = (y * grad_output.detach()).sum()
        (grad_w,) = target.autograd.grad(loss, (w,))
    return grad_w


def conv1d_input(input_size, weight, grad_output, stride=1, padding=0, dilation=1, groups=1):
    return _conv_nd_input_grad(1, input_size, weight, grad_output, stride, padding, dilation, groups)


def conv1d_weight(input, weight_size, grad_output, stride=1, padding=0, dilation=1, groups=1):
    return _conv_nd_weight_grad(1, input, weight_size, grad_output, stride, padding, dilation, groups)


def conv2d_input(input_size, weight, grad_output, stride=1, padding=0, dilation=1, groups=1):
    return _conv_nd_input_grad(2, input_size, weight, grad_output, stride, padding, dilation, groups)


def conv2d_weight(input, weight_size, grad_output, stride=1, padding=0, dilation=1, groups=1):
    return _conv_nd_weight_grad(2, input, weight_size, grad_output, stride, padding, dilation, groups)


def conv3d_input(input_size, weight, grad_output, stride=1, padding=0, dilation=1, groups=1):
    return _conv_nd_input_grad(3, input_size, weight, grad_output, stride, padding, dilation, groups)


def conv3d_weight(input, weight_size, grad_output, stride=1, padding=0, dilation=1, groups=1):
    return _conv_nd_weight_grad(3, input, weight_size, grad_output, stride, padding, dilation, groups)



def _dropout_execute(self, input):
    functional = get_install_context(jt).target_namespace.nn.functional
    apply = functional.dropout2d if isinstance(self, jt.nn.Dropout2d) else functional.dropout
    return apply(input, self.p, self.is_training(), self.inplace)


def _api_flex_mod_create_block_mask(*args, **kwargs):
    from .flex_attention import create_block_mask as _impl
    return _impl(*args, **kwargs)


def _api_flex_mod_and_masks(*args, **kwargs):
    from .flex_attention import and_masks as _impl
    return _impl(*args, **kwargs)


def _api_flex_mod_or_masks(*args, **kwargs):
    from .flex_attention import or_masks as _impl
    return _impl(*args, **kwargs)


def _api_flex_mod_noop_mask(*args, **kwargs):
    from .flex_attention import noop_mask as _impl
    return _impl(*args, **kwargs)


_NOT_INVERTIBLE = object()


def _validate_parametrization_module(parametrization, reference, *, is_first=True):
    ref_shape = tuple(reference.shape)
    ref_dtype = _dtype_to_str(reference.dtype)
    with jt.no_grad():
        if not is_first:
            fwd = parametrization(reference)
            if not isinstance(fwd, jt.Var):
                raise ValueError(
                    f"Parametrization forward must return a Tensor, got {type(fwd).__name__}"
                )
            if tuple(fwd.shape) != ref_shape:
                raise ValueError(
                    f"Registering a parametrization may not change the shape of the tensor: "
                    f"expected {ref_shape}, got {tuple(fwd.shape)}"
                )
            if _dtype_to_str(fwd.dtype) != ref_dtype:
                raise ValueError(
                    f"Registering a parametrization may not change the dtype of the tensor: "
                    f"expected {ref_dtype}, got {_dtype_to_str(fwd.dtype)}"
                )
            if hasattr(parametrization, "right_inverse"):
                try:
                    inv = parametrization.right_inverse(fwd)
                except NotImplementedError:
                    inv = _NOT_INVERTIBLE
                if inv is not _NOT_INVERTIBLE:
                    if not isinstance(inv, jt.Var):
                        raise TypeError("right_inverse of an appended parametrization must return a single Tensor")
                    if tuple(inv.shape) != ref_shape:
                        raise ValueError(
                            f"right_inverse of an appended parametrization must preserve shape: "
                            f"expected {ref_shape}, got {tuple(inv.shape)}"
                        )
                    if _dtype_to_str(inv.dtype) != ref_dtype:
                        raise ValueError(
                            f"right_inverse of an appended parametrization must preserve dtype: "
                            f"expected {ref_dtype}, got {_dtype_to_str(inv.dtype)}"
                        )
            return None
        has_inv = False
        origs = _NOT_INVERTIBLE
        if hasattr(parametrization, "right_inverse"):
            try:
                origs = parametrization.right_inverse(reference)
                has_inv = True
            except NotImplementedError:
                origs = _NOT_INVERTIBLE
        if has_inv:
            if isinstance(origs, jt.Var):
                if _dtype_to_str(origs.dtype) != ref_dtype:
                    raise ValueError(
                        f"right_inverse must return a Tensor with matching dtype: "
                        f"expected {ref_dtype}, got {_dtype_to_str(origs.dtype)}"
                    )
                fwd = parametrization(origs)
            elif (
                isinstance(origs, (tuple, list))
                and len(origs) > 0
                and all(isinstance(v, jt.Var) for v in origs)
            ):
                fwd = parametrization(*origs)
            else:
                raise TypeError("right_inverse must return a Tensor or a non-empty sequence of Tensors")
        else:
            fwd = parametrization(reference)
        if not isinstance(fwd, jt.Var):
            raise ValueError(
                f"Parametrization forward must return a Tensor, got {type(fwd).__name__}"
            )
        if tuple(fwd.shape) != ref_shape:
            raise ValueError(
                f"Registering a parametrization may not change the shape of the tensor: "
                f"expected {ref_shape}, got {tuple(fwd.shape)}"
            )
        if _dtype_to_str(fwd.dtype) != ref_dtype:
            raise ValueError(
                f"Registering a parametrization may not change the dtype of the tensor: "
                f"expected {ref_dtype}, got {_dtype_to_str(fwd.dtype)}"
            )
        return origs


class _ParametrizationList(nn.Module):
    _torch_typed_initializer = True

    def __init__(
        self,
        modules,
        original,
        unsafe=False,
        is_buffer=False,
        is_persistent=True,
        precomputed_origs=None,
    ):
        super().__init__()
        self._unsafe = bool(unsafe)
        self._is_buffer = bool(is_buffer)
        self._is_persistent = bool(is_persistent)
        for idx, mod in enumerate(modules):
            self.add_module(str(idx), mod)
        first = modules[0]
        parameter = get_install_context(jt).target_namespace.nn.Parameter
        has_inv = False
        origs = _NOT_INVERTIBLE
        if hasattr(first, "right_inverse") and precomputed_origs is not _NOT_INVERTIBLE:
            if precomputed_origs is not None:
                origs = precomputed_origs
                has_inv = True
            else:
                try:
                    with jt.no_grad():
                        origs = first.right_inverse(original)
                    has_inv = True
                except NotImplementedError:
                    origs = _NOT_INVERTIBLE
        if has_inv:
            if isinstance(origs, jt.Var):
                self.is_tensor = True
                if isinstance(original, jt.Var):
                    if _dtype_to_str(origs.dtype) != _dtype_to_str(original.dtype):
                        raise ValueError(
                            f"right_inverse must return a Tensor with matching dtype: "
                            f"expected {_dtype_to_str(original.dtype)}, got {_dtype_to_str(origs.dtype)}"
                        )
                    if getattr(origs, "device", None) != getattr(original, "device", None):
                        raise RuntimeError(
                            f"right_inverse must return a Tensor on the same device: "
                            f"expected {getattr(original, 'device', None)}, got {getattr(origs, 'device', None)}"
                        )
                    if tuple(origs.shape) == tuple(original.shape):
                        with jt.no_grad():
                            original.copy_(origs)
                    else:
                        req_grad = bool(getattr(original, "requires_grad", False))
                        with jt.no_grad():
                            original.assign(origs.detach().clone())
                        if not is_buffer:
                            original.requires_grad_(req_grad)
                    if is_buffer:
                        self.register_buffer("original", original, persistent=self._is_persistent)
                    else:
                        self.original = original
                elif is_buffer:
                    self.register_buffer("original", origs.detach().clone(), persistent=self._is_persistent)
                else:
                    self.original = parameter(origs, requires_grad=original.requires_grad)
            elif isinstance(origs, (tuple, list)) and len(origs) > 0 and all(isinstance(v, jt.Var) for v in origs):
                self.is_tensor = False
                self._num_originals = len(origs)
                for idx, val in enumerate(origs):
                    if is_buffer:
                        self.register_buffer(
                            f"original{idx}", val.detach().clone(), persistent=self._is_persistent
                        )
                    else:
                        setattr(self, f"original{idx}", parameter(val, requires_grad=original.requires_grad))
            else:
                raise TypeError("right_inverse must return a Tensor or a non-empty sequence of Tensors")
        else:
            self.is_tensor = True
            if is_buffer:
                self.register_buffer("original", original, persistent=self._is_persistent)
            else:
                self.original = original

    def __getitem__(self, index):
        return tuple(self._modules.values())[index]

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules.values())

    def append(self, parametrization):
        self.add_module(str(len(self._modules)), parametrization)

    def execute(self):
        if self.is_tensor:
            x = getattr(self, "0")(self.original)
        else:
            originals = [getattr(self, f"original{i}") for i in range(self._num_originals)]
            x = getattr(self, "0")(*originals)
        for idx in range(1, len(self._modules)):
            x = getattr(self, str(idx))(x)
        return x

    def right_inverse(self, value):
        with jt.no_grad():
            cur = value
            for idx in range(len(self._modules) - 1, -1, -1):
                mod = getattr(self, str(idx))
                if not hasattr(mod, "right_inverse"):
                    raise RuntimeError(
                        f"parametrization {type(mod).__name__} does not implement right_inverse."
                    )
                cur = mod.right_inverse(cur)
            if self.is_tensor:
                self.original.copy_(cur)
            else:
                for idx, val in enumerate(cur):
                    getattr(self, f"original{idx}").copy_(val)


def _api_parametrize_register_parametrization(module, tensor_name, parametrization, *, unsafe=False):
    context = get_install_context(jt)
    adapt = context.state["nn_class_adapter"]
    host_training = bool(module.is_training())
    if _api_parametrize_is_parametrized(module, tensor_name):
        plist = module.parametrizations[tensor_name]
        if not hasattr(plist, "append"):
            raise ValueError(f"Cannot append parametrization onto {type(plist).__name__} for {tensor_name}")
        if host_training:
            parametrization.train()
        else:
            parametrization.eval()
        if not unsafe:
            with jt.no_grad():
                current = getattr(module, tensor_name)
            _validate_parametrization_module(parametrization, current, is_first=False)
        plist.append(parametrization)
        return module
    params_map = getattr(module, "_parameters", {})
    buffers_map = getattr(module, "_buffers", {})
    is_buffer = False
    is_persistent = True
    if tensor_name in params_map and isinstance(params_map[tensor_name], jt.Var):
        original = params_map[tensor_name]
    elif tensor_name in buffers_map and isinstance(buffers_map[tensor_name], jt.Var):
        original = buffers_map[tensor_name]
        is_buffer = True
        is_persistent = tensor_name not in module.__dict__.get("_non_persistent_buffer_names", ())
    else:
        attr = getattr(module, tensor_name, None)
        if not isinstance(attr, jt.Var):
            raise ValueError(
                f"Module '{type(module).__name__}' does not have a parameter, a buffer, "
                f"or a parametrized element with name '{tensor_name}'"
            )
        original = attr
    already_parametrized = _api_parametrize_is_parametrized(module)
    if not already_parametrized and hasattr(module, "parametrizations"):
        raise ValueError("Module already has an attribute named parametrizations")
    if host_training:
        parametrization.train()
    else:
        parametrization.eval()
    precomputed_origs = (
        None
        if unsafe
        else _validate_parametrization_module(parametrization, original, is_first=True)
    )
    plist = adapt(_ParametrizationList)(
        [parametrization],
        original,
        unsafe=unsafe,
        is_buffer=is_buffer,
        is_persistent=is_persistent,
        precomputed_origs=precomputed_origs,
    )
    if host_training:
        plist.train()
    else:
        plist.eval()
    if not already_parametrized:
        base = type(module)
        parametrized = type(f"Parametrized{base.__name__}", (base,), {
            "__slots__": (),
            "_jittor_weight_norm_base": base,
        })
        module.parametrizations = context.target_namespace.nn.ModuleDict()
        object.__setattr__(module, "__class__", parametrized)

    def get_tensor(owner):
        p_mod = getattr(context.target_namespace.nn.utils, "parametrize", None)
        if p_mod is not None and getattr(p_mod, "_cache_enabled", 0) > 0:
            key = (id(owner), tensor_name)
            if key not in p_mod._cache:
                p_mod._cache[key] = owner.parametrizations[tensor_name]()
            return p_mod._cache[key]
        return owner.parametrizations[tensor_name]()

    def set_tensor(owner, value):
        owner.parametrizations[tensor_name].right_inverse(value)

    delattr(module, tensor_name)
    mod_attrs = module.__dict__
    mod_attrs.get("_parameter_names", set()).discard(tensor_name)
    mod_attrs.get("_non_parameter_names", set()).discard(tensor_name)
    mod_attrs.get("_buffer_names", set()).discard(tensor_name)
    mod_attrs.get("_non_persistent_buffer_names", set()).discard(tensor_name)
    setattr(type(module), tensor_name, property(get_tensor, set_tensor))
    module.parametrizations[tensor_name] = plist
    return module


def _api_parametrize_remove_parametrizations(module, tensor_name, leave_parametrized=True):
    if not _api_parametrize_is_parametrized(module, tensor_name):
        raise ValueError(f"Module does not have a parametrization on {tensor_name}")
    parameters = module.parametrizations[tensor_name]
    base = _api_parametrize_type_before_parametrizations(module)
    parameter = get_install_context(jt).target_namespace.nn.Parameter
    is_buffer = bool(getattr(parameters, "_is_buffer", False))
    is_persistent = bool(getattr(parameters, "_is_persistent", True))
    if not leave_parametrized:
        if not getattr(parameters, "is_tensor", False) or not hasattr(parameters, "original"):
            raise ValueError(
                "Cannot leave unparametrized (`leave_parametrized=False`) a tensor "
                "that is parametrized in terms of a sequence of tensors."
            )
        restored = parameters.original
    else:
        with jt.no_grad():
            computed = parameters()
        orig = getattr(parameters, "original", None) if getattr(parameters, "is_tensor", False) else None
        if isinstance(orig, jt.Var):
            if (
                tuple(orig.shape) == tuple(computed.shape)
                and _dtype_to_str(orig.dtype) == _dtype_to_str(computed.dtype)
            ):
                with jt.no_grad():
                    orig.copy_(computed)
            else:
                req_grad = bool(getattr(orig, "requires_grad", False))
                with jt.no_grad():
                    orig.assign(computed.detach().clone())
                if not is_buffer:
                    orig.requires_grad_(req_grad)
            restored = orig
        else:
            ref_orig = getattr(
                parameters,
                "original",
                getattr(parameters, "original1", getattr(parameters, "original0", computed)),
            )
            req_grad = ref_orig.requires_grad
            with jt.no_grad():
                restored = computed.detach().clone() if is_buffer else parameter(computed, requires_grad=req_grad)
    load_hook = getattr(parameters, "load_hook", None)
    if load_hook is not None:
        load_hook.remove()
    delattr(type(module), tensor_name)
    del module.parametrizations[tensor_name]
    if not module.parametrizations:
        del module.parametrizations
        object.__setattr__(module, "__class__", base)
    if is_buffer:
        module.register_buffer(tensor_name, restored, persistent=is_persistent)
    else:
        module.register_parameter(tensor_name, restored)
    return module


def _api_parametrize_is_parametrized(module, tensor_name=None):
    if "_jittor_weight_norm_base" not in vars(type(module)):
        return False
    if tensor_name is None:
        return bool(module.parametrizations)
    return tensor_name in module.parametrizations


def _api_parametrize_type_before_parametrizations(module):
    return vars(type(module)).get("_jittor_weight_norm_base", type(module))


def _make_parametrize_cached(mod):
    from contextlib import contextmanager

    @contextmanager
    def cached():
        mod._cache_enabled += 1
        try:
            yield
        finally:
            mod._cache_enabled -= 1
            if not mod._cache_enabled:
                mod._cache = {}

    return cached


def _api_parametrizations_orthogonal(module, *a, **k):
    return module


def _api_prune_is_pruned(module):
    return False


def _api_F_relu_(input):
    """Applies the rectified linear unit function element-wise in-place."""
    from .functional import _api_F_relu
    return _api_F_relu(input, inplace=True)


class _WeightNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def execute(self, gain, direction):
        return _normalized_weight(direction, gain, self.dim)

    def right_inverse(self, weight):
        return _norm_except_dim(weight, self.dim), weight


class _WeightNormParameters(nn.Module):
    _torch_typed_initializer = True

    def __init__(self, weight, normalization):
        super().__init__()
        self.add_module("0", normalization)
        parameter = get_install_context(jt).target_namespace.nn.Parameter
        with jt.no_grad():
            gain, direction = normalization.right_inverse(weight)
            self.original0 = parameter(gain, requires_grad=weight.requires_grad)
            self.original1 = parameter(direction, requires_grad=weight.requires_grad)

    def __getitem__(self, index):
        return tuple(self._modules.values())[index]

    def execute(self):
        return getattr(self, "0")(self.original0, self.original1)

    def right_inverse(self, weight):
        with jt.no_grad():
            gain, direction = getattr(self, "0").right_inverse(weight)
            self.original0.copy_(gain)
            self.original1.copy_(direction)


def _api_parametrizations_weight_norm(module, name="weight", dim=0):
    if _api_parametrize_is_parametrized(module, name):
        raise ValueError(f"Weight normalization already exists on {name}")
    context = get_install_context(jt)
    adapt = context.state["nn_class_adapter"]
    _api_parametrize_register_parametrization(
        module, name, adapt(_WeightNorm)(dim), unsafe=True
    )

    def load_legacy_state(state, prefix, *_):
        gain, direction = prefix + name + "_g", prefix + name + "_v"
        if gain in state and direction in state:
            stem = prefix + "parametrizations." + name
            state[stem + ".original0"] = state.pop(gain)
            state[stem + ".original1"] = state.pop(direction)

    module.parametrizations[name].load_hook = module._register_load_state_dict_pre_hook(
        load_legacy_state
    )
    return module

def _api_parametrizations_spectral_norm(module, name="weight", n_power_iterations=1, eps=1e-12, dim=None):
    from ..compat_final_batch45 import parametrized_spectral_norm
    return parametrized_spectral_norm(module, name=name, n_power_iterations=n_power_iterations, eps=eps, dim=dim)


class Upsample(nn.Module):
    def __init__(self, size=None, scale_factor=None, mode="nearest",
                 align_corners=None, recompute_scale_factor=None):
        super().__init__()
        self.size = size
        self.scale_factor = (tuple(float(f) for f in scale_factor) if isinstance(scale_factor, tuple)
                             else (float(scale_factor) if scale_factor else None))
        self.mode, self.align_corners, self.recompute_scale_factor = mode, align_corners, recompute_scale_factor

    def execute(self, input):
        F = get_install_context(jt).target_namespace.nn.functional
        return F.interpolate(
            input,
            size=self.size,
            scale_factor=self.scale_factor,
            mode=self.mode,
            align_corners=self.align_corners,
            recompute_scale_factor=self.recompute_scale_factor,
        )
