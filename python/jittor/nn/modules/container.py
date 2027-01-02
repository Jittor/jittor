"""Neural-network module containers."""

import collections
import collections.abc
import inspect
import threading
import types

import jittor as jt
import jittor._core.module as _core_module
from jittor._core.module import _WALK_CHILDREN


def _is_stock_sequential_init(init):
    return (
        init is Sequential.__init__
        or bool(getattr(init, "_is_stock_sequential_init", False))
        or (
            getattr(init, "__wrapped__", None) is Sequential.__init__
            and getattr(init, "native", None) in (Sequential, ModuleList)
        )
    )


_MISSING = object()


def _can_fast_slice_sequential(target_cls, sliced):
    if (
        inspect.getattr_static(type(target_cls), "__call__", _MISSING) is not type.__call__
        or inspect.getattr_static(target_cls, "__new__", _MISSING) is not object.__new__
        or inspect.getattr_static(target_cls, "__getattribute__", _MISSING) is not object.__getattribute__
        or inspect.getattr_static(target_cls, "__setattr__", _MISSING) is not Sequential.__setattr__
        or inspect.getattr_static(target_cls, "add_module", _MISSING) is not Sequential.add_module
        or inspect.getattr_static(target_cls, "_modules", _MISSING) is not inspect.getattr_static(Sequential, "_modules", _MISSING)
        or inspect.getattr_static(target_cls, "layers", _MISSING) is not _MISSING
        or not _is_stock_sequential_init(inspect.getattr_static(target_cls, "__init__", _MISSING))
    ):
        return False
    owner = inspect.getattr_static(target_cls, "_nn_frontend_owner", None)
    frontend_module = None if owner is None else owner.Module
    for _, value in sliced:
        if value is None:
            continue
        if not callable(value) or isinstance(value, type):
            return False
        if frontend_module is not None and not isinstance(value, frontend_module):
            return False
    return True


def _slice_container_cls(cls):
    """Return the nearest Sequential class in MRO that accepts ``(OrderedDict,)``."""
    if cls is Sequential or cls is ModuleList or _is_stock_sequential_init(cls.__init__):
        return cls
    for candidate in cls.__mro__:
        if candidate is Sequential or candidate is ModuleList:
            return candidate
        if not issubclass(candidate, Sequential):
            continue
        init = candidate.__init__
        if _is_stock_sequential_init(init):
            return candidate
        try:
            params = list(inspect.signature(init).parameters.values())[1:]
        except (TypeError, ValueError):
            continue
        if (
            params
            and params[0].kind is inspect.Parameter.VAR_POSITIONAL
            and all(
                p.kind is inspect.Parameter.VAR_KEYWORD
                or (
                    p.kind is inspect.Parameter.KEYWORD_ONLY
                    and p.default is not inspect.Parameter.empty
                )
                for p in params[1:]
            )
        ):
            return candidate
    return Sequential


_RESERVED_SEQUENTIAL_ATTRS = frozenset((
    "layers", "_modules", "is_train", "training", "_requires_grad", "_amp_level",
))
_PROTECTED_INTERNAL_ATTRS = frozenset((
    "layers",
    "_modules",
    "_parameters",
    "_buffers",
    "_buffer_names",
    "_non_persistent_buffer_names",
    "_non_persistent_buffers_set",
    "_parameter_names",
    "_non_parameter_names",
    "_hook_table_created",
    "_hook_meta",
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
    "_state_dict_hooks",
    "_load_state_dict_pre_hooks",
    "_load_state_dict_post_hooks",
    "_state_dict_hook_options",
    "_requires_grad",
    "_amp_level",
    "_nn_frontend_owner",
    "_native_parameter_construction",
    "is_train",
    "training",
))
_LAYERS_LOOKUP_STATE = threading.local()


def _is_mutable_mapping(value):
    tv = type(value)
    return tv is collections.OrderedDict or tv is dict or isinstance(value, collections.abc.MutableMapping)


def _class_attr_descriptor(cls, key):
    for base in cls.__mro__:
        ns = base.__dict__
        if key in ns:
            return ns[key]
    return _MISSING


def _is_data_descriptor(cls, key):
    desc = _class_attr_descriptor(cls, key)
    return desc is not _MISSING and (
        hasattr(desc, "__set__") or hasattr(desc, "__delete__")
    )


def _lookup_layers_attr(container):
    active = getattr(_LAYERS_LOOKUP_STATE, "active", None)
    if active is None:
        active = set()
        _LAYERS_LOOKUP_STATE.active = active
    cid = id(container)
    if cid in active:
        return None
    active.add(cid)
    try:
        return getattr(container, "layers")
    except (AttributeError, KeyError):
        return None
    finally:
        active.discard(cid)


def _sequential_layers_map(container):
    cls = type(container)
    if cls is Sequential or cls is ModuleList:
        layers = container.__dict__.get("layers")
    else:
        desc = _class_attr_descriptor(cls, "layers")
        if desc is not _MISSING and (hasattr(desc, "__set__") or hasattr(desc, "__delete__")):
            layers = _lookup_layers_attr(container)
        else:
            layers = container.__dict__.get("layers")
            if layers is None and desc is not _MISSING:
                layers = _lookup_layers_attr(container)
    if layers is None:
        return None
    return layers if _is_mutable_mapping(layers) else None


def _clear_shadowed_attr(container, key, layers):
    if (
        not isinstance(key, str)
        or key in _PROTECTED_INTERNAL_ATTRS
        or _is_data_descriptor(type(container), key)
    ):
        return
    attrs = container.__dict__
    if key in attrs and attrs[key] is not layers:
        del attrs[key]
    attrs.get("_buffer_names", set()).discard(key)
    attrs.get("_non_persistent_buffer_names", set()).discard(key)
    attrs.get("_parameter_names", set()).discard(key)
    attrs.get("_non_parameter_names", set()).discard(key)


def _layer_children(container):
    """The ``(key, submodule)`` pairs `Sequential.dfs` descends into."""
    return [(key, value) for key, value in container.layers.items() if isinstance(value, jt.Module)]


class Sequential(jt.Module):
    def __init__(self, *args):
        self.layers = collections.OrderedDict()
        for mod in args:
            if mod is None:
                continue  # torch: ModuleList(None) -> empty
            if isinstance(mod, collections.OrderedDict):
                for key, module in mod.items():
                    self.add_module(key, module)
            elif isinstance(mod, (list, tuple, types.GeneratorType)) or (
                hasattr(mod, "__iter__") and not isinstance(mod, jt.Module)
            ):
                # torch's ModuleList accepts ANY iterable of modules (incl. a
                # generator, e.g. DINO: ModuleList(build(l) for l in layers)).
                for module in mod:
                    self.append(module)
            else:
                self.append(mod)
        self.__dict__["_modules"] = self.layers
        self._parameters
        self._buffers

    def _resolve_key(self, idx):
        if isinstance(idx, str):
            return idx
        keys = list(self.layers.keys())
        if isinstance(idx, int):
            if idx < 0:
                idx += len(keys)
            if not (0 <= idx < len(keys)):
                raise IndexError("index {} is out of range".format(idx))
            return keys[idx]
        raise TypeError("indices must be integers or str, not {}".format(type(idx).__name__))

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            sliced = list(self.layers.items())[idx]
            target_cls = _slice_container_cls(type(self))
            if _can_fast_slice_sequential(target_cls, sliced):
                items = collections.OrderedDict(
                    (str(key), value) for key, value in sliced
                )
                result = object.__new__(target_cls)
                result_dict = result.__dict__
                result_dict["layers"] = items
                result_dict["_modules"] = items
                result._parameters
                result._buffers
                return result
            items = collections.OrderedDict(sliced)
            return target_cls(items)
        if isinstance(idx, str):
            if idx in self.layers:
                return self.layers[idx]
            raise KeyError(idx)
        if idx in self.layers:
            return self.layers[idx]
        return list(self.layers.values())[idx]

    def __setitem__(self, idx, module):
        key = self._resolve_key(idx)
        if getattr(type(self), "_nn_frontend_owner", None) is not None:
            return setattr(self, key, module)
        self.add_module(key, module)

    def __delitem__(self, idx):
        numeric_contiguous = all(
            k == str(i) for i, k in enumerate(self.layers.keys())
        )
        if isinstance(idx, slice):
            keys = list(self.layers.keys())[idx]
            for key in keys:
                del self.layers[key]
        else:
            key = self._resolve_key(idx)
            del self.layers[key]
        if numeric_contiguous:
            self.layers = collections.OrderedDict(
                (str(i), v) for i, v in enumerate(self.layers.values())
            )
            self.__dict__["_modules"] = self.layers

    def __iter__(self):
        return self.layers.values().__iter__()

    def keys(self):
        return self.layers.keys()

    def values(self):
        return self.layers.values()

    def items(self):
        return self.layers.items()

    def execute(self, x):
        for key, layer in self.layers.items():
            x = layer(x)
        return x

    def dfs(self, parents, k, callback, callback_leave, recurse=True):
        n_children = len(self.layers)
        ret = callback(parents, k, self, n_children)
        if ret == False:  # noqa: E712
            return
        parents.append(self)
        if recurse:
            for key, value in _layer_children(self):
                value.dfs(parents, key, callback, callback_leave)
        parents.pop()
        if callback_leave:
            callback_leave(parents, k, self, n_children)

    def append(self, mod):
        # torch's ModuleList stores None children (e.g. HRNet's _make_fuse_layers
        # appends None for the identity/same-resolution path and checks `is not None`
        # in forward). Accept None as a placeholder instead of asserting.
        idx = len(self.layers)
        while str(idx) in self.layers:
            idx += 1
        key = str(idx)
        if mod is not None:
            assert callable(mod), f"Module <{type(mod)}> is not callable"
            assert not isinstance(mod, type), "Module is not a type"
        reg_hook = _core_module._MODULE_REGISTRATION_HOOK
        if reg_hook is not None:
            mod = reg_hook(self, key, mod)
            if mod is not None:
                assert callable(mod), f"Module <{type(mod)}> is not callable"
                assert not isinstance(mod, type), "Module is not a type"
        self.layers[key] = mod
        return self

    def extend(self, mods):
        # torch.nn.ModuleList.extend: append every module from an iterable
        # (mmdet PVT does `layers.extend([...])` when assembling backbone stages).
        for module in mods:
            self.append(module)
        return self

    def insert(self, index, mod):
        # torch.nn.ModuleList.insert: insert before `index`, shifting the
        # (string-keyed) tail. Rebuild the OrderedDict with contiguous int keys.
        assert callable(mod) and not isinstance(mod, type)
        values = list(self.layers.values())
        count = len(values)
        if index < 0:
            index += count
        index = max(0, min(index, count))
        values.insert(index, mod)
        self.layers = collections.OrderedDict((str(i), value) for i, value in enumerate(values))
        self.__dict__["_modules"] = self.layers
        return self

    def add_module(self, name, mod):
        key = str(name)
        if mod is not None:
            assert callable(mod), f"Module <{type(mod)}> is not callable"
            assert not isinstance(mod, type), "Module is not a type"
        reg_hook = _core_module._MODULE_REGISTRATION_HOOK
        if reg_hook is not None:
            mod = reg_hook(self, key, mod)
            if mod is not None:
                assert callable(mod), f"Module <{type(mod)}> is not callable"
                assert not isinstance(mod, type), "Module is not a type"
        layers = self.layers
        layers[key] = mod
        _clear_shadowed_attr(self, key, layers)

    def __len__(self):
        return len(self.layers)

    def named_children(self):
        memo = set()
        childs = []
        for name, child in self.layers.items():
            if child is not None and id(child) not in memo:
                memo.add(id(child))
                childs.append((name, child))
        return childs

    @property
    def _modules(self):
        layers = self.layers
        self.__dict__["_modules"] = layers
        return layers

    @_modules.setter
    def _modules(self, value):
        self.layers = value
        synced = _sequential_layers_map(self)
        self.__dict__["_modules"] = value if synced is None else synced

    def __delattr__(self, key) -> None:
        layers = self.__dict__.get("layers")
        if isinstance(layers, (collections.OrderedDict, dict)) and key in layers:
            del layers[key]
            return
        super().__delattr__(key)

    def __setattr__(self, key, value) -> None:
        if getattr(type(self), "_nn_frontend_owner", None) is not None:
            super().__setattr__(key, value)
            return
        sync_modules = False
        if isinstance(key, str):
            is_mapping = (
                not isinstance(value, jt.Module) and _is_mutable_mapping(value)
            )
            if key == "layers":
                if is_mapping:
                    sync_modules = True
                else:
                    layers = _sequential_layers_map(self)
                    if layers is not None and "layers" in layers:
                        self.add_module("layers", value)
                        return
            elif (
                key not in _RESERVED_SEQUENTIAL_ATTRS
                and not _is_data_descriptor(type(self), key)
            ):
                layers = _sequential_layers_map(self)
                if layers is not None:
                    if is_mapping and self.__dict__.get(key) is layers:
                        sync_modules = True
                    elif key in layers or isinstance(value, jt.Module):
                        self.add_module(key, value)
                        return
        super().__setattr__(key, value)
        if sync_modules:
            synced = _sequential_layers_map(self)
            if synced is not None:
                self.__dict__["_modules"] = synced

    def __delattr__(self, key) -> None:
        if isinstance(key, str):
            if key == "layers":
                layers = _sequential_layers_map(self)
                if layers is not None and "layers" in layers:
                    del layers["layers"]
                    return
                raise AttributeError(
                    f"'{type(self).__name__}' object has no attribute 'layers'"
                )
            if not _is_data_descriptor(type(self), key):
                layers = _sequential_layers_map(self)
                if layers is not None and key in layers:
                    attrs = self.__dict__
                    if (
                        key in attrs
                        and attrs[key] is not layers
                        and (
                            key in attrs.get("_buffer_names", ())
                            or key in attrs.get("_parameter_names", ())
                            or key in attrs.get("_non_parameter_names", ())
                        )
                    ):
                        super().__delattr__(key)
                        attrs.get("_parameter_names", set()).discard(key)
                        attrs.get("_non_parameter_names", set()).discard(key)
                    del layers[key]
                    return
        super().__delattr__(key)
        attrs = self.__dict__
        attrs.get("_parameter_names", set()).discard(key)
        attrs.get("_non_parameter_names", set()).discard(key)

    def __getattr__(self, key):
        if isinstance(key, str) and key not in _RESERVED_SEQUENTIAL_ATTRS:
            layers = _sequential_layers_map(self)
            if layers is not None and key in layers:
                return layers[key]
        return super().__getattr__(key)


__all__ = ["Sequential"]


_WALK_CHILDREN[Sequential.dfs] = _layer_children
_core_module._SEQ_DFS = Sequential.dfs


class ModuleList(Sequential):
    pass
