import abc
import contextlib
from ...fidelity import Fidelity, register_fidelity
from ..compiler import _func_resolve

def _functional_call(target, parameters, args=(), kwargs=None):
    return target(*args, **(kwargs or {}))

register_fidelity("torch.nn.utils.stateless.functional_call", _functional_call,
    Fidelity.UNIMPLEMENTED, "Calls the target with its existing parameters; supplied replacements are ignored")

@contextlib.contextmanager
def _reparametrize_module(
    module,
    parameters_and_buffers,
    tie_weights=False,
    strict=False,
    stack_weights=False,
):
    """Temporarily rebind parameters and buffers on ``module`` and restore on exit."""
    if isinstance(parameters_and_buffers, (list, tuple)):
        merged = {}
        for mapping in parameters_and_buffers:
            merged.update(mapping)
        parameters_and_buffers = merged
    else:
        parameters_and_buffers = dict(parameters_and_buffers)

    tied_aliases = {}
    if tie_weights:
        for attr_map_name in ("named_parameters", "named_buffers"):
            finder = getattr(module, attr_map_name, None)
            if finder is None:
                continue
            try:
                pairs = list(finder(remove_duplicate=False))
            except TypeError:
                pairs = list(finder())
            for full_name, tensor in pairs:
                if tensor is not None:
                    tied_aliases.setdefault(id(tensor), []).append(full_name)

    saved = []
    seen_targets = set()
    try:
        for name, val in parameters_and_buffers.items():
            owner, attr = _func_resolve(module, name)
            has_attr = hasattr(owner, attr)
            if strict and not has_attr:
                raise RuntimeError(
                    f"Unexpected key {name!r} in parameters_and_buffers for {type(module).__name__}"
                )
            orig = getattr(owner, attr, None)
            key = (id(owner), attr)
            if key not in seen_targets:
                saved.append((owner, attr, orig, has_attr))
                seen_targets.add(key)
            setattr(owner, attr, val)
            if tie_weights and orig is not None:
                for alias_name in tied_aliases.get(id(orig), ()):
                    alias_owner, alias_attr = _func_resolve(module, alias_name)
                    alias_key = (id(alias_owner), alias_attr)
                    if alias_key not in seen_targets:
                        saved.append((alias_owner, alias_attr, getattr(alias_owner, alias_attr, None), True))
                        seen_targets.add(alias_key)
                        setattr(alias_owner, alias_attr, val)
        yield
    finally:
        for owner, attr, orig, had_attr in reversed(saved):
            if had_attr:
                setattr(owner, attr, orig)
            elif hasattr(owner, attr):
                delattr(owner, attr)


def abc_base(name, *concrete):
    base = abc.ABCMeta(name, (object,), {})
    for item in concrete:
        if isinstance(item, type):
            base.register(item)
    return base



def install_parity(ctx):
    import abc
    import importlib
    g = ctx.jittor_module
    registry = ctx.registry
    nn = g.nn
    modules = registry.get("torch.nn.modules")


    conv = registry.ensure("torch.nn.modules.conv")
    conv._ConvNd = getattr(
        conv,
        "_ConvNd",
        abc_base(
            "_ConvNd",
            getattr(nn, "Conv", None),
            getattr(nn, "Conv1d", None),
            getattr(nn, "Conv2d", None),
            getattr(nn, "Conv3d", None),
        ),
    )
    conv._ConvTransposeNd = getattr(
        conv,
        "_ConvTransposeNd",
        abc_base(
            "_ConvTransposeNd",
            getattr(nn, "ConvTranspose", None),
            getattr(nn, "ConvTranspose1d", None),
            getattr(nn, "ConvTranspose2d", None),
            getattr(nn, "ConvTranspose3d", None),
        ),
    )
    conv._ConvTransposeMixin = conv._ConvTransposeNd
    for name in ("Conv1d", "Conv2d", "Conv3d", "ConvTranspose1d", "ConvTranspose2d", "ConvTranspose3d"):
        value = getattr(nn, name, None)
        if value is not None:
            setattr(conv, name, value)
    modules.conv = conv

    pooling = nn.modules.pooling
    registry.publish("torch.nn.modules.pooling", pooling)
    pooling._MaxPoolNd = getattr(
        pooling,
        "_MaxPoolNd",
        abc_base(
            "_MaxPoolNd",
            getattr(nn, "Pool", None),
            getattr(nn, "MaxPool1d", None),
            getattr(nn, "MaxPool2d", None),
            getattr(nn, "MaxPool3d", None),
        ),
    )
    pooling._AvgPoolNd = getattr(
        pooling,
        "_AvgPoolNd",
        abc_base(
            "_AvgPoolNd",
            getattr(nn, "AvgPool1d", None),
            getattr(nn, "AvgPool2d", None),
            getattr(nn, "AvgPool3d", None),
        ),
    )
    pooling._AdaptiveAvgPoolNd = getattr(
        pooling,
        "_AdaptiveAvgPoolNd",
        abc_base(
            "_AdaptiveAvgPoolNd",
            getattr(nn, "AdaptiveAvgPool1d", None),
            getattr(nn, "AdaptiveAvgPool2d", None),
            getattr(nn, "AdaptiveAvgPool3d", None),
        ),
    )
    pooling._AdaptiveMaxPoolNd = getattr(
        pooling,
        "_AdaptiveMaxPoolNd",
        abc_base(
            "_AdaptiveMaxPoolNd",
            getattr(nn, "AdaptiveMaxPool1d", None),
            getattr(nn, "AdaptiveMaxPool2d", None),
            getattr(nn, "AdaptiveMaxPool3d", None),
        ),
    )
    pooling._MaxUnpoolNd = getattr(
        pooling,
        "_MaxUnpoolNd",
        abc_base(
            "_MaxUnpoolNd",
            getattr(nn, "MaxUnpool1d", None),
            getattr(nn, "MaxUnpool2d", None),
            getattr(nn, "MaxUnpool3d", None),
        ),
    )
    for name in (
        "AdaptiveMaxPool1d", "FractionalMaxPool2d", "FractionalMaxPool3d",
        "MaxUnpool2d", "MaxUnpool3d",
    ):
        value = getattr(nn, name, None)
        if value is not None and not hasattr(pooling, name):
            setattr(pooling, name, value)
    modules.pooling = pooling

    padding = registry.ensure("torch.nn.modules.padding")
    padding._ConstantPadNd = getattr(
        padding,
        "_ConstantPadNd",
        abc_base(
            "_ConstantPadNd",
            getattr(nn, "ConstantPad1d", None),
            getattr(nn, "ConstantPad2d", None),
            getattr(nn, "ConstantPad3d", None),
            getattr(nn, "ZeroPad1d", None),
            getattr(nn, "ZeroPad2d", None),
            getattr(nn, "ZeroPad3d", None),
        ),
    )
    padding._ReflectionPadNd = getattr(
        padding,
        "_ReflectionPadNd",
        abc_base(
            "_ReflectionPadNd",
            getattr(nn, "ReflectionPad1d", None),
            getattr(nn, "ReflectionPad2d", None),
            getattr(nn, "ReflectionPad3d", None),
        ),
    )
    padding._ReplicationPadNd = getattr(
        padding,
        "_ReplicationPadNd",
        abc_base(
            "_ReplicationPadNd",
            getattr(nn, "ReplicationPad1d", None),
            getattr(nn, "ReplicationPad2d", None),
            getattr(nn, "ReplicationPad3d", None),
        ),
    )
    padding._CircularPadNd = getattr(
        padding,
        "_CircularPadNd",
        abc_base(
            "_CircularPadNd",
            getattr(nn, "CircularPad1d", None),
            getattr(nn, "CircularPad2d", None),
            getattr(nn, "CircularPad3d", None),
        ),
    )
    for name in (
        "ConstantPad1d", "ConstantPad2d", "ConstantPad3d", "ZeroPad2d",
        "ReflectionPad1d", "ReflectionPad2d", "ReplicationPad1d", "ReplicationPad2d",
    ):
        value = getattr(nn, name, None)
        if value is not None and not hasattr(padding, name):
            setattr(padding, name, value)
    modules.padding = padding

    instancenorm = registry.ensure("torch.nn.modules.instancenorm")
    instancenorm._InstanceNorm = getattr(
        instancenorm,
        "_InstanceNorm",
        abc_base(
            "_InstanceNorm",
            getattr(nn, "InstanceNorm", None),
            getattr(nn, "InstanceNorm1d", None),
            getattr(nn, "InstanceNorm2d", None),
            getattr(nn, "InstanceNorm3d", None),
        ),
    )
    modules.instancenorm = instancenorm

    loss_mod = registry.ensure("torch.nn.modules.loss")
    if not hasattr(loss_mod, "_Loss"):
        class _Loss(nn.Module):
            def __init__(self, size_average=None, reduce=None, reduction="mean"):
                super().__init__()
                if size_average is not None or reduce is not None:
                    if size_average is False or reduce is False:
                        self.reduction = "sum" if size_average is False else "none"
                    else:
                        self.reduction = "mean"
                else:
                    self.reduction = reduction
        loss_mod._Loss = _Loss
    if not hasattr(loss_mod, "_WeightedLoss"):
        class _WeightedLoss(loss_mod._Loss):
            def __init__(self, weight=None, size_average=None, reduce=None, reduction="mean"):
                super().__init__(size_average, reduce, reduction)
                self.register_buffer("weight", weight)
        loss_mod._WeightedLoss = _WeightedLoss
    modules.loss = loss_mod

    stateless = registry.ensure("torch.nn.utils.stateless")
    stateless.functional_call = getattr(
        getattr(g, "func", None),
        "functional_call",
        _functional_call,
    )
    stateless._reparametrize_module = _reparametrize_module
    nn.utils.stateless = stateless

    rnn_mod = registry.ensure("torch.nn.modules.rnn")
    rnn_mod.RNNCellBase = getattr(
        rnn_mod,
        "RNNCellBase",
        abc_base(
            "RNNCellBase",
            getattr(nn, "RNNCell", None),
            getattr(nn, "LSTMCell", None),
            getattr(nn, "GRUCell", None),
        ),
    )
    for name in ("RNNBase", "RNN", "LSTM", "GRU", "RNNCell", "LSTMCell", "GRUCell"):
        value = getattr(nn, name, None)
        if value is not None:
            setattr(rnn_mod, name, value)
    modules.rnn = rnn_mod

    sparse_mod = registry.ensure("torch.nn.modules.sparse")
    for name in ("Embedding", "EmbeddingBag"):
        value = getattr(nn, name, None)
        if value is not None:
            setattr(sparse_mod, name, value)
    modules.sparse = sparse_mod
