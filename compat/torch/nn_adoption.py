"""Per-construction graph rewriting; external objects are never rewritten."""
from collections import OrderedDict
import inspect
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
            for name, item in vars(value).items():
                if name == "_modules":
                    continue
                setattr(result, name, self.adapt_value(item))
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
    if not replacements:
        return ()
    # Only direct attributes have a registration slot in this module.
    # Container entries and parameters owned by children keep their own owner.
    names = []
    rewrite = ParameterRewrite(adoption.protected, replacements)
    for name, value in tuple(vars(module).items()):
        replacement = rewrite.replace(value)
        if replacement is not value:
            setattr(module, name, replacement)
            if isinstance(replacement, owner.Parameter):
                names.append(name)
    return tuple(names)
