import abc
import collections.abc
import contextlib
from ...fidelity import Fidelity, register_fidelity
from ..compiler import _func_resolve


def _functional_call(module, parameter_and_buffer_dicts, args=None, kwargs=None, *,
                     tie_weights=True, strict=False):
    if isinstance(parameter_and_buffer_dicts, (tuple, list)):
        if not all(isinstance(part, dict) for part in parameter_and_buffer_dicts):
            raise ValueError("Expected all elements of parameter_and_buffer_dicts to be dictionaries")
        counts = collections.Counter(key for part in parameter_and_buffer_dicts for key in part)
        duplicates = [key for key, count in counts.items() if count > 1]
        if duplicates:
            raise ValueError(f"{duplicates} appeared in multiple dictionaries; "
                             "behavior of functional call is ambiguous")
    elif not isinstance(parameter_and_buffer_dicts, dict):
        raise ValueError("Expected parameter_and_buffer_dicts to be a dict, or a list/tuple "
                         f"of dicts, but got {type(parameter_and_buffer_dicts)}")

    if args is None:
        args = ()
    elif not isinstance(args, tuple):
        args = (args,)
    with _reparametrize_module(module, parameter_and_buffer_dicts,
                               tie_weights=tie_weights, strict=strict):
        return module(*args, **(kwargs or {}))


register_fidelity("torch.nn.utils.stateless.functional_call", _functional_call,
                  Fidelity.APPROXIMATE, "Temporarily swap registered tensors and restore module state")


@contextlib.contextmanager
def _reparametrize_module(
    module,
    parameters_and_buffers,
    tie_weights=False,
    strict=False,
    stack_weights=False,
):
    """Temporarily rebind parameters and buffers on ``module`` and restore on exit."""
    orig_mapping = (
        parameters_and_buffers
        if isinstance(parameters_and_buffers, collections.abc.MutableMapping)
        else None
    )
    if isinstance(parameters_and_buffers, (list, tuple)):
        params_map = {}
        for mapping in parameters_and_buffers:
            params_map.update(mapping)
    else:
        params_map = dict(parameters_and_buffers)

    all_named_tensors = {}
    for attr_map_name in ("named_parameters", "named_buffers"):
        finder = getattr(module, attr_map_name, None)
        if finder is None:
            continue
        try:
            pairs = list(finder(remove_duplicate=False))
        except TypeError:
            pairs = list(finder())
        for full_name, tensor in pairs:
            all_named_tensors[full_name] = tensor

    if tie_weights:
        tensor_to_names = {}
        for full_name, tensor in all_named_tensors.items():
            if tensor is not None:
                tensor_to_names.setdefault(id(tensor), set()).add(full_name)
        tied_names_map = {}
        for tied_names in tensor_to_names.values():
            if len(tied_names) > 1:
                for tname in tied_names:
                    tied_names_map[tname] = tied_names
        given_tied = {name for name in params_map if name in tied_names_map}
        for given_name in given_tied:
            tied_names = tied_names_map[given_name]
            present = [tname for tname in tied_names if tname in given_tied]
            if len(present) > 1 and len({id(params_map[tname]) for tname in present}) != 1:
                raise ValueError(
                    f"functional_call got multiple values for keys {sorted(tied_names)}, "
                    f"which are tied. Consider using tie_weights=False"
                )
        untied = dict(params_map)
        for given_name in given_tied:
            for tied_name in tied_names_map[given_name]:
                untied[tied_name] = params_map[given_name]
    else:
        untied = params_map

    if strict:
        valid_keys = set(all_named_tensors.keys())
        supplied_keys = set(untied.keys())
        missing_keys = [k for k in all_named_tensors if k not in supplied_keys]
        unexpected_keys = [k for k in untied if k not in valid_keys]
        error_msgs = []
        if unexpected_keys:
            error_msgs.append(
                f"Unexpected key(s): {', '.join(map(repr, unexpected_keys))}."
            )
        if missing_keys:
            error_msgs.append(
                f"Missing key(s): {', '.join(map(repr, missing_keys))}."
            )
        if error_msgs:
            mod_name = (
                module._get_name()
                if hasattr(module, "_get_name")
                else type(module).__name__
            )
            raise RuntimeError(
                "Error(s) in reparametrizing for {}:\n\t{}".format(
                    mod_name, "\n\t".join(error_msgs)
                )
            )

    saved = []
    seen_targets = set()
    try:
        for name, val in untied.items():
            owner, attr = _func_resolve(module, name)
            has_attr = hasattr(owner, attr)
            orig = getattr(owner, attr, None)
            key = (id(owner), attr)
            # Functional replacements may be ordinary differentiable tensors.
            # Remember the original registration even if forward rebinds it.
            registry = None
            if attr in owner._parameters:
                registry = owner._parameters
            elif attr in owner._buffers:
                registry = owner._buffers
            if stack_weights or key not in seen_targets:
                saved.append((owner, attr, orig, has_attr, registry))
                seen_targets.add(key)
            if registry is not None:
                registry[attr] = val
            else:
                setattr(owner, attr, val)
        yield
    finally:
        updated_entries = {}
        if orig_mapping is not None:
            for name in orig_mapping:
                try:
                    owner, attr = _func_resolve(module, name)
                except (AttributeError, KeyError, IndexError, TypeError, ValueError):
                    continue
                if hasattr(owner, attr):
                    updated_entries[name] = getattr(owner, attr)
        for owner, attr, orig, had_attr, registry in reversed(saved):
            if registry is not None:
                registry[attr] = orig
            elif had_attr:
                setattr(owner, attr, orig)
            elif hasattr(owner, attr):
                delattr(owner, attr)
        if updated_entries:
            orig_mapping.update(updated_entries)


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
    from jittor.nn.functional.loss import _legacy_reduction
    if not hasattr(loss_mod, "_Loss"):
        class _Loss(nn.Module, metaclass=abc.ABCMeta):
            def __init__(self, size_average=None, reduce=None, reduction="mean"):
                super().__init__()
                self.reduction = _legacy_reduction(reduction, size_average, reduce)
        loss_mod._Loss = _Loss
    if not hasattr(loss_mod, "_WeightedLoss"):
        class _WeightedLoss(loss_mod._Loss):
            def __init__(self, weight=None, size_average=None, reduce=None, reduction="mean"):
                super().__init__(size_average, reduce, reduction)
                self.register_buffer("weight", weight)
        loss_mod._WeightedLoss = _WeightedLoss
    for _lname in (
        "L1Loss", "MSELoss", "KLDivLoss", "CTCLoss", "HuberLoss", "SmoothL1Loss",
        "MarginRankingLoss", "CosineEmbeddingLoss", "GaussianNLLLoss",
        "PoissonNLLLoss", "MultiLabelMarginLoss", "BCEWithLogitsLoss",
    ):
        _lcls = getattr(nn, _lname, None)
        if isinstance(_lcls, type):
            setattr(loss_mod, _lname, _lcls)
            if isinstance(loss_mod._Loss, abc.ABCMeta):
                loss_mod._Loss.register(_lcls)
    for _wlname in ("BCELoss", "CrossEntropyLoss", "NLLLoss"):
        _wlcls = getattr(nn, _wlname, None)
        if isinstance(_wlcls, type):
            setattr(loss_mod, _wlname, _wlcls)
            if isinstance(loss_mod._WeightedLoss, abc.ABCMeta):
                loss_mod._WeightedLoss.register(_wlcls)
    modules.loss = loss_mod

    stateless = registry.ensure("torch.nn.utils.stateless")
    g.func.functional_call = stateless.functional_call = _functional_call
    g.functional_call = _functional_call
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
