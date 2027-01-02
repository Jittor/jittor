"""Dimension-specific, lazy and synchronized Torch BatchNorm modules."""

from .lazy import LazyModuleMixin, is_lazy


def _make_lazy_batch_norm(torch, eager):
    nn = torch.nn

    class LazyBatchNorm(LazyModuleMixin, nn.BatchNorm):
        __slots__ = ()
        cls_to_become = eager

        def __init__(self, eps=1e-5, momentum=0.1, affine=True,
                     track_running_stats=True, device=None, dtype=None):
            nn.Module.__init__(self)
            self.num_features = 0
            self.eps = eps
            self.momentum = momentum
            self.affine = affine
            self.track_running_stats = track_running_stats
            self.is_train = True
            for name in ("weight", "bias"):
                param = nn.UninitializedParameter(device=device, dtype=dtype) if affine else None
                self.register_parameter(name, param)
            for name in ("running_mean", "running_var"):
                buf = nn.UninitializedBuffer(device=device, dtype=dtype) if track_running_stats else None
                self.register_buffer(name, buf)
            counter = torch.zeros((), dtype=torch.int64, device=device) if track_running_stats else None
            self.register_buffer("num_batches_tracked", counter)
            self._initialize_hook = self.register_forward_pre_hook(self._infer_parameters, with_kwargs=True)
            self._load_hook = self.register_load_state_dict_pre_hook(self._materialize_for_load)

        def initialize_parameters(self, input):
            # A loaded checkpoint (or a fully stateless module) leaves
            # num_features at zero in Torch, with no tensors left to infer.
            if not self.has_uninitialized_params():
                return
            # Preserve Torch's IndexError if there is no channel to infer.
            self.num_features = tuple(input.shape)[1]
            with torch.no_grad():
                for name, value in (("weight", 1), ("bias", 0), ("running_mean", 0), ("running_var", 1)):
                    holder = getattr(self, name)
                    if is_lazy(holder):
                        holder.materialize((self.num_features,))
                        holder.fill_(value)

        def _materialize_for_load(self, module, state, prefix, *args):
            for name in ("weight", "bias", "running_mean", "running_var"):
                current = getattr(self, name)
                saved = state.get(prefix + name)
                if is_lazy(current) and saved is not None and not is_lazy(saved):
                    current.materialize(saved.shape)

        def _infer_parameters(self, module, args, kwargs):
            super()._infer_parameters(module, args, kwargs)
            if "input" in kwargs:
                return (kwargs["input"],), {}

    LazyBatchNorm.__name__ = LazyBatchNorm.__qualname__ = "Lazy" + eager.__name__
    LazyBatchNorm.__module__ = "torch.nn.modules.batchnorm"
    return LazyBatchNorm


def _make_sync_batch_norm(nn):
    class SyncBatchNorm(nn.BatchNorm):
        __slots__ = ()
        _sync = True
        _torch_batch_norm = True

        def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                     track_running_stats=True, process_group=None, device=None, dtype=None):
            super().__init__(num_features, eps=eps, momentum=momentum, affine=affine,
                             track_running_stats=track_running_stats, device=device, dtype=dtype)
            object.__setattr__(self, "process_group", process_group)

        @classmethod
        def convert_sync_batchnorm(cls, module, process_group=None):
            result = module
            if isinstance(module, nn.BatchNorm):
                result = cls(module.num_features, module.eps, module.momentum, module.affine,
                             module.track_running_stats, process_group)
                # Optimizers and checkpoints must keep seeing the original tensors.
                if module.affine:
                    result.weight, result.bias = module.weight, module.bias
                for name in ("running_mean", "running_var", "num_batches_tracked"):
                    result.register_buffer(name, getattr(module, name))
                result.training = module.training
                if hasattr(module, "qconfig"):
                    result.qconfig = module.qconfig
            for name, child in module.named_children():
                converted = cls.convert_sync_batchnorm(child, process_group)
                if result is not module or converted is not child:
                    result.add_module(name, converted)
            return result

    SyncBatchNorm.__module__ = "torch.nn.modules.batchnorm"
    SyncBatchNorm.__qualname__ = "SyncBatchNorm"
    return SyncBatchNorm


def _batch_norm_init(
    self,
    num_features,
    eps=1e-5,
    momentum=0.1,
    affine=True,
    track_running_stats=True,
    device=None,
    dtype=None,
):
    type(self)._orig_bn_init(
        self,
        num_features,
        eps,
        momentum,
        affine,
        True,
        False,
        track_running_stats,
        device,
        dtype,
    )
    vars(self).pop("sync", None)


_batch_norm_init.__qualname__ = "_BatchNorm.__init__"


def install_batch_norm(torch, namespace):
    nn = torch.nn
    if not hasattr(nn.BatchNorm, "_orig_bn_init"):
        nn.BatchNorm._orig_bn_init = vars(nn.BatchNorm)["__init__"]
    nn.BatchNorm.__init__ = _batch_norm_init
    namespace._NormBase = namespace._BatchNorm = namespace.BatchNorm = nn.BatchNorm
    # Native BatchNorm{1,2,3}d are aliases. Keep one Torch-order initializer and
    # distinct frontend types, with SyncBatchNorm as a sibling.
    for name, ranks in (("BatchNorm1d", (2, 3)), ("BatchNorm2d", (4,)), ("BatchNorm3d", (5,))):
        eager = getattr(nn, name)
        if eager is nn.BatchNorm:
            eager = type(name, (nn.BatchNorm,), {
                "__module__": namespace.__name__, "__slots__": (),
                "__init__": _batch_norm_init,
                "_torch_batch_norm": True, "_expected_input_ranks": ranks,
            })
        lazy = getattr(nn, "Lazy" + name, None)
        if lazy is None:
            lazy = _make_lazy_batch_norm(torch, eager)
        for layer in (eager, lazy):
            for target in (nn, nn.modules, namespace):
                setattr(target, layer.__name__, layer)
    if not hasattr(nn, "SyncBatchNorm"):
        nn.SyncBatchNorm = _make_sync_batch_norm(nn)
    namespace.SyncBatchNorm = nn.modules.SyncBatchNorm = nn.SyncBatchNorm
