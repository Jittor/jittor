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
        if _is_primitive(value):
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
        if _is_primitive(value):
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


def adopt_owned_children(owner, module, external):
    adoption = ChildAdoption(owner, module, external)
    for name, value in tuple(vars(module).items()):
        replacement = adoption.adapt_value(value)
        if replacement is not value:
            setattr(module, name, replacement)
    return adoption.protected


_ROLE_SETS = ("_parameter_names", "_non_parameter_names", "_buffer_names",
              "_non_persistent_buffer_names", "_module_none_names")


def registration_snapshot(module):
    """A reused initializer may already have a legitimate registration."""
    attrs = vars(module)
    if not attrs:
        return {}
    saved = attrs.copy()
    for key in _ROLE_SETS:
        if key in saved:
            saved[key] = saved[key].copy()
    return saved


def _restore_slot(attrs, before, name):
    if name in before:
        attrs[name] = before[name]
    else:
        attrs.pop(name, None)
    for role in _ROLE_SETS:
        if name in before.get(role, ()):
            attrs.setdefault(role, set()).add(name)
        elif role in attrs:
            attrs[role].discard(name)


def publish_owned_parameters(owner, module, protected, frozen, before):
    # Role names may identify ParameterList entries, not Python attributes.
    # Replace by object identity through the owned container graph.
    roles = tuple(module._var_roles())
    protected.update(id(value) for _, value, role in roles
                     if role in ("buffer", "non_persistent_buffer"))
    replacements = {}
    for _, parameter, role in roles:
        if (role != "parameter" or id(parameter) in protected
                or not isinstance(parameter, owner.tensor_type)
                or isinstance(parameter, owner.Parameter)):
            continue
        if id(parameter) not in replacements:
            differentiable = dtype_name(parameter.dtype) in (
                "float16", "bfloat16", "float32", "float64", "complex64", "complex128")
            replacements[id(parameter)] = owner.Parameter(
                parameter, requires_grad=not frozen and differentiable)
    if not replacements:
        return

    # Remove every provisional native slot before invoking any override.
    # Keep raw objects alive while their identities key the alias rewrite.
    attrs = vars(module)
    staged = [(key, value) for key, value in attrs.items() if id(value) in replacements]
    for name, _ in staged:
        _restore_slot(attrs, before, name)
    try:
        for name, raw in staged:
            module.register_parameter(name, replacements[id(raw)])
            # An override can replace the proposed value through _parameters,
            # or decline it. Never publish a declined tensor through an alias.
            replacements[id(raw)] = attrs.get(name)
    except BaseException:
        for name, _ in staged:
            _restore_slot(attrs, before, name)
        raise

    # ParameterList entries and recurrent weight lists have no direct slot.
    rewrite = ParameterRewrite(protected, replacements)
    for name, value in tuple(attrs.items()):
        replacement = rewrite.replace(value)
        if replacement is not value:
            object.__setattr__(module, name, replacement)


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
    is_stock_seq = (
        mod_cls is owner._adapted_sequential_type
        or mod_cls is owner.sequential_type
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
            raise TypeError(f"cannot assign '{tv.__name__}' as child module '{name}'")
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
            raise TypeError(f"cannot assign '{tv.__name__}' as child module '{name}'")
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


def validate_module_setattr_overwrite(
    owner, attributes, name, tv, is_param, is_var, is_mod, is_buffer_wrapper
):
    if name.startswith("_") or is_param:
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
            "(torch.Tensor or None expected)"
        )
