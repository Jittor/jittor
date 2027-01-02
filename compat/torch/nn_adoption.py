"""Per-construction graph rewriting; external objects are never rewritten."""
from collections import OrderedDict
import collections
import inspect
from jittor.nn.modules.container import (
    _RESERVED_SEQUENTIAL_ATTRS,
    _clear_shadowed_attr,
    _is_data_descriptor,
    _is_mutable_mapping,
    _sequential_layers_map,
)
import types
from typing import Any

from jittor._core.dtypes import dtype_name


_PRIMITIVE_TYPES = (int, float, bool, str, bytes, type(None))


_EMPTY_EXTERNAL = frozenset()
_SEQUENTIAL_OWNED_ATTRS = frozenset((
    "layers",
    "_modules",
    "_parameters",
    "_buffers",
    "_native_parameter_construction",
))


def _is_primitive(value):
    kind = type(value)
    return (value is None or kind is int or kind is float or kind is bool
            or kind is str or kind is bytes)


def _constructor_external_objects(owner, args, kwargs):
    for value in args:
        if not _is_primitive(value):
            return owner.external_objects(args, kwargs)
    if kwargs:
        for value in kwargs.values():
            if not _is_primitive(value):
                return owner.external_objects(args, kwargs)
    return _EMPTY_EXTERNAL


def _is_adopted_sequential_container(owner, module):
    attrs = vars(module)
    layers = attrs.get("layers")
    if not isinstance(layers, dict):
        return False
    if not attrs.keys() <= _SEQUENTIAL_OWNED_ATTRS:
        return False
    frontend_module = owner.Module
    for value in layers.values():
        if value is not None and not isinstance(value, frontend_module):
            return False
    return True


_MISSING = object()


def _can_skip_sequential_external_scan(owner, native, module, args):
    cls = type(module)
    if (
        inspect.getattr_static(cls, "__getattribute__", _MISSING) is not object.__getattribute__
        or inspect.getattr_static(cls, "__setattr__", _MISSING) is not inspect.getattr_static(native, "__setattr__", _MISSING)
        or inspect.getattr_static(cls, "add_module", _MISSING) is not inspect.getattr_static(native, "add_module", _MISSING)
        or inspect.getattr_static(cls, "append", _MISSING) is not inspect.getattr_static(native, "append", _MISSING)
        or inspect.getattr_static(cls, "_modules", _MISSING) is not inspect.getattr_static(native, "_modules", _MISSING)
        or inspect.getattr_static(cls, "layers", _MISSING) is not _MISSING
    ):
        return False
    if not vars(module).keys() <= _SEQUENTIAL_OWNED_ATTRS:
        return False
    frontend_module = owner.Module
    for arg in args:
        if arg is None:
            continue
        arg_type = type(arg)
        if arg_type is OrderedDict:
            for key, item in arg.items():
                if type(key) is not str:
                    return False
                if item is not None and not isinstance(item, frontend_module):
                    return False
        elif arg_type is list or arg_type is tuple:
            for item in arg:
                if item is not None and not isinstance(item, frontend_module):
                    return False
        elif (
            isinstance(arg, frontend_module)
            and not isinstance(arg, (OrderedDict, list, tuple, types.GeneratorType))
        ):
            continue
        else:
            return False
    return True


class ChildAdoption:
    def __init__(self, owner, module, external):
        self.owner = owner
        self.external = external
        self.protected = set(external)
        self.memo = {id(module): module}

    def adapt_value(self, value):
        if type(value) in _PRIMITIVE_TYPES:
            return value
        if id(value) in self.external:
            return value
        if id(value) in self.memo:
            return self.memo[id(value)]
        owner = self.owner
        if isinstance(value, owner.native_module):
            # Shared native children retain all tensor identities, even when
            # those tensors are also exposed directly on the enclosing module.
            self.protected.update(owner.external_objects((value,), {}))
            if isinstance(value, owner.Module):
                return value
            native_type = type(value)
            if not native_type.__module__.startswith("jittor.nn.modules."):
                return value
            result: Any = object.__new__(owner.adapt_class(native_type))
            self.memo[id(value)] = result
            vars(result)["_native_parameter_construction"] = True
            try:
                for name, item in vars(value).items():
                    if name == "_modules":
                        continue
                    setattr(result, name, self.adapt_value(item))
            finally:
                vars(result).pop("_native_parameter_construction", None)
            # A persistent child view belongs to its containing instance.
            # Rebind a copied view while keeping all actual children shared.
            result._modules
            return result
        if isinstance(value, dict):
            rebuilt: Any = value.copy()
            self.memo[id(value)] = rebuilt
            for name, item in value.items():
                rebuilt[name] = self.adapt_value(item)
            return rebuilt
        if isinstance(value, list):
            result = []
            self.memo[id(value)] = result
            result.extend(self.adapt_value(item) for item in value)
            return result
        if isinstance(value, tuple):
            items = tuple(self.adapt_value(item) for item in value)
            if all(item is original for item, original in zip(items, value)):
                return value
            if type(value) is tuple:
                result = items
            elif hasattr(value, "_fields"):
                result = type(value)(*items)
            else:
                return value
            self.memo[id(value)] = result
            return result
        return value


class ParameterRewrite:
    def __init__(self, protected, replacements):
        self.protected = protected
        self.replacements = replacements
        self.memo = {}

    def replace(self, value):
        if type(value) in _PRIMITIVE_TYPES:
            return value
        if id(value) in self.protected:
            return value
        if id(value) in self.replacements:
            return self.replacements[id(value)]
        if id(value) in self.memo:
            return self.memo[id(value)]
        if isinstance(value, dict):
            rebuilt: Any = value.copy()
            self.memo[id(value)] = rebuilt
            for key, item in value.items():
                rebuilt[key] = self.replace(item)
            return rebuilt
        if isinstance(value, list):
            rebuilt = []
            self.memo[id(value)] = rebuilt
            rebuilt.extend(self.replace(item) for item in value)
            return rebuilt
        if isinstance(value, tuple):
            items = tuple(self.replace(item) for item in value)
            if all(item is old for item, old in zip(items, value)):
                return value
            if type(value) is tuple:
                rebuilt = items
            elif hasattr(value, "_fields"):
                rebuilt = type(value)(*items)
            else:
                return value
            self.memo[id(value)] = rebuilt
            return rebuilt
        return value


def adopt_owned_children(owner, module, external, frozen=False):
    adoption = ChildAdoption(owner, module, external)
    for name, value in tuple(vars(module).items()):
        replacement = adoption.adapt_value(value)
        if replacement is not value:
            setattr(module, name, replacement)
    # Role names may identify ParameterList entries, not Python attributes.
    # Replace by object identity through the owned container graph.
    roles = tuple(module._var_roles())
    adoption.protected.update(id(value) for _, value, role in roles
                              if role in ("buffer", "non_persistent_buffer"))
    replacements = {}
    for _, parameter, role in roles:
        if (role != "parameter" or id(parameter) in adoption.protected
                or not isinstance(parameter, owner.tensor_type)
                or isinstance(parameter, owner.Parameter)):
            continue
        if id(parameter) not in replacements:
            differentiable = dtype_name(parameter.dtype) in (
                "float16", "bfloat16", "float32", "float64", "complex64", "complex128")
            replacements[id(parameter)] = owner.Parameter(
                parameter, requires_grad=not frozen and differentiable)
    if replacements:
        rewrite = ParameterRewrite(adoption.protected, replacements)
        for name, value in tuple(vars(module).items()):
            replacement = rewrite.replace(value)
            if replacement is not value:
                setattr(module, name, replacement)


_SEQUENTIAL_BOOL_STATE_ATTRS = frozenset(("is_train", "training", "_requires_grad"))
_SEQUENTIAL_MAPPING_STATE_ATTRS = frozenset((
    "layers",
    "_modules",
    "_parameters",
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
))


def sequential_module_setattr_step(module, owner, attributes, name, value, tv):
    """Handle Torch Sequential child replacement and state writes in ``module_setattr``.

    Returns ``(handled, sync_sequential_modules)``.
    """
    if tv is bool and name in _SEQUENTIAL_BOOL_STATE_ATTRS:
        object.__setattr__(module, name, value)
        return True, False
    if tv is int and name == "_amp_level":
        object.__setattr__(module, name, value)
        return True, False
    mod_cls = type(module)
    is_stock_seq = mod_cls in (
        owner._adapted_sequential_type,
        owner.sequential_type,
        owner._adapted_modulelist_type,
        owner.modulelist_type,
    )
    if tv is int or tv is float or tv is bool or tv is str or tv is bytes:
        if is_stock_seq:
            layers = attributes.get("layers")
            tl = type(layers)
            if tl is not collections.OrderedDict and tl is not dict:
                layers = _sequential_layers_map(module)
        else:
            layers = _sequential_layers_map(module)
        if layers is not None and name in layers:
            raise TypeError(
                f"cannot assign '{tv.__name__}' as child module '{name}' "
                "(torch.nn.Module or None expected)"
            )
        if name in attributes.get("_buffer_names", ()):
            return False, False
        object.__setattr__(module, name, value)
        return True, False
    is_child_value = value is None or isinstance(value, owner.native_module)
    is_mapping = not is_child_value and _is_mutable_mapping(value)
    if is_mapping and name in _SEQUENTIAL_MAPPING_STATE_ATTRS:
        return False, (name == "layers")
    if is_stock_seq:
        layers = attributes.get("layers")
        tl = type(layers)
        if tl is not collections.OrderedDict and tl is not dict:
            layers = _sequential_layers_map(module)
    else:
        layers = _sequential_layers_map(module)
    if layers is None:
        return False, False
    if is_mapping and attributes.get(name) is layers:
        return False, True
    if name in layers:
        if not is_child_value:
            raise TypeError(
                f"cannot assign '{tv.__name__}' as child module '{name}' "
                "(torch.nn.Module or None expected)"
            )
        # Sequential's registry, traversal and forward all read this mapping.
        layers[name] = value
        _clear_shadowed_attr(module, name, layers)
        return True, False
    if (
        is_child_value
        and value is not None
        and name not in _RESERVED_SEQUENTIAL_ATTRS
        and not _is_data_descriptor(mod_cls, name)
    ):
        layers[name] = value
        _clear_shadowed_attr(module, name, layers)
        return True, False
    return False, False


def sync_sequential_modules_attr(module, attributes):
    synced = _sequential_layers_map(module)
    if synced is not None:
        attributes["_modules"] = synced

def _recurrent_all_weights(module):
    """Resolve live parameters in Torch layer, direction and gate-group order."""
    names = ["weight_ih", "weight_hh"]
    if module.bias:
        names.extend(("bias_ih", "bias_hh"))
    if module.proj_size:
        names.append("weight_hr")
    directions = ("", "_reverse") if module.bidirectional else ("",)
    return [
        [getattr(module, f"{name}_l{layer}{direction}") for name in names]
        for layer in range(module.num_layers)
        for direction in directions
    ]


def remove_sequential_child_slot(module, owner, name):
    if isinstance(module, owner.sequential_type) and isinstance(name, str):
        layers = _sequential_layers_map(module)
        if layers is not None and name in layers:
            del layers[name]


def validate_module_setattr_overwrite(
    owner, attributes, name, tv, is_param, is_var, is_mod, is_buffer_wrapper
):
    if is_param:
        return
    existing = attributes.get(name)
    if name in attributes.get("_parameter_names", ()) or isinstance(existing, owner.Parameter):
        raise TypeError(
            f"cannot assign '{tv.__name__}' as parameter '{name}' "
            "(torch.nn.Parameter or None expected)"
        )
    if not is_mod and (
        isinstance(existing, owner.native_module)
        or (existing is None and name in attributes.get("_module_none_names", ()))
    ):
        raise TypeError(
            f"cannot assign '{tv.__name__}' as child module '{name}' "
            "(torch.nn.Module or None expected)"
        )
    if (not is_var and not is_mod and not is_buffer_wrapper
            and name in attributes.get("_buffer_names", ())):
        raise TypeError(
            f"cannot assign '{tv.__name__}' as buffer '{name}' "
            "(torch.nn.Buffer, torch.Tensor or None expected)"
        )


def _init_group_norm(native_init, module, num_groups, num_channels, eps=1e-5,
                     affine=True, device=None, dtype=None, *, is_train=True):
    # The frontend applies device and dtype around the native initializer.
    native_init(module, num_groups, num_channels, eps, affine, is_train)


def _init_instance_norm(native_init, module, num_features, eps=1e-5, momentum=0.1,
                        affine=False, track_running_stats=False, device=None,
                        dtype=None, *, is_train=True, sync=True):
    native_init(module, num_features, eps, 0.1, affine, is_train, sync)
    module.momentum = momentum
    module.track_running_stats = bool(track_running_stats)
    if not affine:
        module.weight = None
        module.bias = None
    if module.track_running_stats:
        backend = module._nn_frontend_owner.backend
        module.register_buffer(
            "running_mean", backend.zeros((num_features,), dtype="float32").stop_grad()
        )
        module.register_buffer(
            "running_var", backend.ones((num_features,), dtype="float32").stop_grad()
        )
        module.register_buffer(
            "num_batches_tracked", backend.array(0, dtype="int64").stop_grad()
        )
    else:
        module.register_buffer("running_mean", None)
        module.register_buffer("running_var", None)
        module.register_buffer("num_batches_tracked", None)


def _verify_instance_norm_spatial(x, batched):
    s_start = 2 if batched else 1
    if x.ndim <= s_start:
        return
    n_spatial = 1
    for d in range(s_start, x.ndim):
        n_spatial *= int(x.shape[d])
    if n_spatial == 1:
        dims = [int(s) for s in x.shape]
        if not batched:
            dims = [1] + dims
        raise ValueError(f"Expected more than 1 spatial element when training, got input size torch.Size({dims})")


def _instance_norm_execute(self, x):
    backend = self._nn_frontend_owner.backend
    ndim, spatial_rank = x.ndim, self._spatial_dims
    if not self.track_running_stats:
        _verify_instance_norm_spatial(x, spatial_rank is None or ndim != spatial_rank + 1)
        return self._torch_native_layer.execute(self, x)
    if spatial_rank is not None and ndim not in (spatial_rank + 1, spatial_rank + 2):
        raise ValueError(f"expected {spatial_rank + 1}D or {spatial_rank + 2}D input (got {ndim}D input)")
    batched = spatial_rank is None or ndim == spatial_rank + 2
    use_input_stats = self.is_training() or self.running_mean is None or self.running_var is None
    if use_input_stats:
        _verify_instance_norm_spatial(x, batched)
    channel_axis = 1 if batched else 0
    c = int(self.num_features)
    if x.shape[channel_axis] != c:
        raise ValueError(f"expected {c} channels, got {x.shape[channel_axis]}")
    spatial_dims = tuple(range(channel_axis + 1, ndim))
    bcast_shape = (1,) * channel_axis + (c,) + (1,) * len(spatial_dims)
    if use_input_stats:
        mean = x.mean(dims=spatial_dims, keepdims=True)
        diff = x - mean
        var = (diff * diff).mean(dims=spatial_dims, keepdims=True)
        out = diff / backend.sqrt(var + self.eps)
        if self.is_training() and self.running_mean is not None and self.running_var is not None:
            n_spatial = 1
            for d in spatial_dims:
                n_spatial *= int(x.shape[d])
            with backend.no_grad():
                factor = 0.0 if self.momentum is None else float(self.momentum)
                var_unbiased = var * (float(n_spatial) / float(n_spatial - 1)) if n_spatial > 1 else var
                if batched:
                    stat_mean = mean.mean(dims=(0,)).reshape((c,))
                    stat_var = var_unbiased.mean(dims=(0,)).reshape((c,))
                else:
                    stat_mean = mean.reshape((c,))
                    stat_var = var_unbiased.reshape((c,))
                self.running_mean.assign(
                    (1.0 - factor) * self.running_mean + factor * stat_mean.cast(self.running_mean.dtype)
                )
                self.running_var.assign(
                    (1.0 - factor) * self.running_var + factor * stat_var.cast(self.running_var.dtype)
                )
    else:
        r_mean = self.running_mean.reshape(bcast_shape).cast(x.dtype)
        r_var = self.running_var.reshape(bcast_shape).cast(x.dtype)
        out = (x - r_mean) / backend.sqrt(r_var + self.eps)
    if self.weight is not None:
        out = out * self.weight.reshape(bcast_shape)
    if self.bias is not None:
        out = out + self.bias.reshape(bcast_shape)
    return out


def _reset_multihead_parameters(module, dtype_name=None):
    # The Torch frontend owns the public init namespace. Resolve it afresh
    # so normal initialization scopes and user overrides are observed, and
    # keep existing Parameter objects rather than reassigning casts.
    owner = type(module)._nn_frontend_owner
    init = owner.modules[id(owner.backend.nn)].init
    if module._qkv_same_embed_dim:
        init.xavier_uniform_(module.in_proj_weight)
    else:
        init.xavier_uniform_(module.q_proj_weight)
        init.xavier_uniform_(module.k_proj_weight)
        init.xavier_uniform_(module.v_proj_weight)
    if module.in_proj_bias is not None:
        init.constant_(module.in_proj_bias, 0.0)
        init.constant_(module.out_proj.bias, 0.0)
    if module.bias_k is not None:
        init.xavier_normal_(module.bias_k)
    if module.bias_v is not None:
        init.xavier_normal_(module.bias_v)


_MISSING_ATTR = object()


def has_custom_register_parameter(module):
    owner = getattr(type(module), "_nn_frontend_owner", None)
    default = getattr(owner, "default_register_parameter", None)
    if default is None:
        return False
    return (
        "register_parameter" in vars(module)
        or getattr(type(module), "register_parameter", None) is not default
    )


def has_custom_register_buffer(module):
    owner = getattr(type(module), "_nn_frontend_owner", None)
    default = getattr(owner, "default_register_buffer", None)
    if default is None:
        return False
    return (
        "register_buffer" in vars(module)
        or getattr(type(module), "register_buffer", None) is not default
    )


def call_custom_register_parameter(module, attributes, name, value):
    param_names = attributes.get("_parameter_names", ())
    cleared = False
    had_attr = False
    prev_val = None
    saved_sets = ()
    if name not in param_names:
        had_attr = name in attributes
        tracked = []
        for set_name in (
            "_non_parameter_names",
            "_buffer_names",
            "_non_persistent_buffer_names",
            "_module_none_names",
        ):
            slot_set = attributes.get(set_name)
            if slot_set is not None and name in slot_set:
                tracked.append(slot_set)
        if had_attr or tracked:
            cleared = True
            if had_attr:
                prev_val = attributes.pop(name)
            for slot_set in tracked:
                slot_set.discard(name)
            saved_sets = tuple(tracked)
    try:
        module.register_parameter(name, value)
    except BaseException:
        if cleared:
            if had_attr:
                attributes[name] = prev_val
            for slot_set in saved_sets:
                slot_set.add(name)
        raise


def notify_custom_registrations(module, external, *, notify_buffers=True):
    attrs = vars(module)
    if attrs.pop("_torch_custom_params_registered", False):
        notify_params = False
    else:
        notify_params = has_custom_register_parameter(module)
    if notify_params:
        for pname in tuple(attrs.get("_parameter_names", ())):
            pval = attrs.get(pname, _MISSING_ATTR)
            if pval is _MISSING_ATTR:
                continue
            if pval is not None and id(pval) in external:
                continue
            module.register_parameter(pname, pval)
    if notify_buffers and has_custom_register_buffer(module):
        non_persistent = attrs.get("_non_persistent_buffer_names", ())
        for bname in tuple(attrs.get("_buffer_names", ())):
            bval = attrs.get(bname, _MISSING_ATTR)
            if bval is _MISSING_ATTR:
                continue
            if bval is not None and id(bval) in external:
                continue
            module.register_buffer(bname, bval, persistent=bname not in non_persistent)
