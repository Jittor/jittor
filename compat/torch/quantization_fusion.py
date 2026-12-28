"""Eager QAT activation grouping for the Torch frontend."""
from copy import deepcopy

from .quantization import _torch_ns


def _pair_init(self, layer, activation):
    nn = _torch_ns().nn
    if type(layer) is not self._layer_type or type(activation) is not nn.ReLU:
        raise AssertionError(f"invalid layers for {type(self).__name__}")
    nn.Sequential.__init__(self, layer, activation)


def _linear_relu_init(self, linear, relu):
    _pair_init(self, linear, relu)


def _conv_relu_init(self, conv, relu):
    _pair_init(self, conv, relu)


def _activation_group(layers, is_qat, additional_fuser_method_mapping=None):
    torch = _torch_ns()
    nn = torch.nn
    signature = tuple(type(layer) for layer in layers)
    rule = (additional_fuser_method_mapping or {}).get(signature)
    if rule is not None:
        group = rule(is_qat, *layers)
    else:
        intrinsic = torch.ao.nn.intrinsic
        pairs = {(nn.Linear, nn.ReLU): intrinsic.LinearReLU,
                 (nn.Conv2d, nn.ReLU): intrinsic.ConvReLU2d}
        if signature not in pairs:
            raise AssertionError(f"no QAT fuser registered for {signature}")
        group = pairs[signature](*layers)
    # Keep boundary hooks on the fused operation. Inner hooks stay on the layer.
    for layer, table, register in (
        (layers[0], "_forward_pre_hooks", group.register_forward_pre_hook),
        (layers[-1], "_forward_hooks", group.register_forward_hook),
    ):
        hooks = getattr(layer, table)
        meta = vars(layer).get("_hook_meta", {})
        for key, entry in list(hooks.items()):
            fn, options = layer._unpack_hook(key, entry, meta)
            register(fn, **options)
            del hooks[key]
            meta.pop(key, None)
    result = [group]
    for _ in layers[1:]:
        identity = nn.Identity()
        identity.train(layers[0].training)
        result.append(identity)
    return result


def _locate(root, path):
    parts = path.split(".")
    for name in parts[:-1]:
        root = getattr(root, name)
    return root, parts[-1]


def fuse_modules_qat(model, modules_to_fuse, inplace=False, fuser_func=_activation_group,
                     fuse_custom_config_dict=None):
    """Group float modules before QAT. This does not convert weights to integers."""
    result = model if inplace else deepcopy(model)
    config = fuse_custom_config_dict or {}
    mapping = config.get("additional_fuser_method_mapping", {})
    groups = list(modules_to_fuse)
    if all(isinstance(key, str) for key in groups):
        groups = [groups]
    for group in groups:
        targets = [_locate(result, key) for key in group]
        layers = [getattr(parent, key) for parent, key in targets]
        replacements = fuser_func(layers, True, mapping)
        if len(replacements) != len(targets):
            raise ValueError("one replacement is required per fused module")
        for (parent, key), new_layer in zip(targets, replacements):
            setattr(parent, key, new_layer)
    return result


def bind_activation_fusion(ctx):
    """Construct intrinsic types once per installed frontend."""
    modules = ctx.registry.module_map
    package = ctx.registry.ensure("torch.ao.nn.intrinsic")
    modules["torch.ao.nn"].intrinsic = package
    nn = ctx.state["nn_frontend"]
    pairs = (("LinearReLU", nn.Linear, _linear_relu_init),
             ("ConvReLU2d", nn.Conv2d, _conv_relu_init))
    for name, layer, init in pairs:
        if getattr(getattr(package, name, None), "_layer_type", None) is not layer:
            cls = type(name, (nn.Sequential,), {
                "__module__": package.__name__, "__init__": init,
                "_layer_type": layer, "__doc__": f"QAT pair of {layer.__name__} and ReLU.",
            })
            setattr(package, name, cls)
    api = ctx.registry.ensure("torch.ao.quantization.fuse_modules")
    api.fuse_modules_qat = fuse_modules_qat
    modules["torch.ao.quantization"].fuse_modules_qat = fuse_modules_qat
