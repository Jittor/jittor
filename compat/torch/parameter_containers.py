"""Installation-owned parameter containers with module-level behavior owners."""

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any, Iterable, Tuple, cast


def _as_parameter(container, value):
    parameter_type = type(container)._parameter_type
    if isinstance(value, parameter_type):
        return value
    if isinstance(value, cast(Any, type(container))._tensor_base):
        return parameter_type(value)
    return value


class ParameterListAdapter:
    __slots__ = ()

    def __init__(self, values=None):
        super().__init__()
        self._values = []
        if values is not None:
            self.extend(values)

    def _var_attrs(self):
        return [(str(index), value) for index, value in enumerate(self._values)
                if isinstance(value, cast(Any, type(self))._tensor_base)]

    def _get_var_slot(self, name):
        if isinstance(name, str) and name.isdigit() and int(name) < len(self._values):
            return self._values[int(name)]
        return cast(Any, super())._get_var_slot(name)

    def _set_var_slot(self, name, value):
        if isinstance(name, str) and name.isdigit() and int(name) < len(self._values):
            self._values[int(name)] = value
            return
        cast(Any, super())._set_var_slot(name, value)

    def _del_var_slot(self, name):
        if isinstance(name, str) and name.isdigit() and int(name) < len(self._values):
            del self._values[int(name)]
            return
        cast(Any, super())._del_var_slot(name)

    def __len__(self):
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return type(self)(self._values[index])
        return self._values[index]

    def __getattr__(self, name):
        values = vars(self).get("_values", ())
        if name.isdigit() and int(name) < len(values):
            return values[int(name)]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        values = vars(self).get("_values")
        if values is not None and name.isdigit() and int(name) < len(values):
            values[int(name)] = _as_parameter(self, value)
            return
        super().__setattr__(name, value)

    def __setitem__(self, index, value):
        if isinstance(index, slice):
            raise TypeError("ParameterList assignment requires an integer index")
        self._values[index] = _as_parameter(self, value)

    def append(self, value):
        self._values.append(_as_parameter(self, value))
        return self

    def extend(self, values):
        if isinstance(values, cast(Any, type(self))._tensor_base):
            raise TypeError("ParameterList.extend expects an iterable of parameters")
        for value in values:
            self.append(value)
        return self

    def insert(self, index, value):
        self._values.insert(index, _as_parameter(self, value))
        return self

    def __iadd__(self, values):
        return self.extend(values)

class ParameterDictAdapter:
    __slots__ = ()

    def __init__(self, values=None):
        super().__init__()
        self._values = OrderedDict()
        if values is not None:
            self.update(values)

    def _var_attrs(self):
        return [(key, value) for key, value in self._values.items()
                if isinstance(value, cast(Any, type(self))._tensor_base)]

    def _get_var_slot(self, name):
        if name in self._values:
            return self._values[name]
        return cast(Any, super())._get_var_slot(name)

    def _set_var_slot(self, name, value):
        if name in self._values or name not in self.__dict__:
            self._values[name] = value
            return
        cast(Any, super())._set_var_slot(name, value)

    def _del_var_slot(self, name):
        if name in self._values:
            del self._values[name]
            return
        cast(Any, super())._del_var_slot(name)

    def __len__(self):
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def __contains__(self, key):
        return key in self._values

    def __getitem__(self, key):
        return self._values[key]

    def __getattr__(self, name):
        values = vars(self).get("_values", {})
        if name in values:
            return values[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        values = vars(self).get("_values")
        if values is not None and name in values:
            values[name] = _as_parameter(self, value)
            return
        super().__setattr__(name, value)

    def __setitem__(self, key, value):
        if not isinstance(key, str):
            raise TypeError("ParameterDict keys must be strings")
        if not key or "." in key:
            raise KeyError("ParameterDict keys must be nonempty and contain no dots")
        if key not in self._values and hasattr(self, key):
            raise KeyError("ParameterDict key conflicts with an existing attribute: " + key)
        self._values[key] = _as_parameter(self, value)

    def __delitem__(self, key):
        del self._values[key]

    def keys(self):
        return self._values.keys()

    def values(self):
        return self._values.values()

    def items(self):
        return self._values.items()

    def get(self, key, default=None):
        return self._values.get(key, default)

    def update(self, values):
        if isinstance(values, Mapping) and not isinstance(values, (OrderedDict, ParameterDictAdapter)):
            entries: Iterable[Tuple[Any, Any]] = sorted(values.items())
        elif isinstance(values, (Mapping, ParameterDictAdapter)):
            entries = values.items()
        else:
            entries = values
        for key, value in entries:
            self[key] = value

    def clear(self):
        self._values.clear()

    def pop(self, key):
        return self._values.pop(key)

    def setdefault(self, key, default=None):
        if key not in self:
            self[key] = default
        return self[key]

    def copy(self):
        return type(self)(self.items())



def make_parameter_containers(module_type, parameter_type, tensor_base):
    configuration = {
        "__module__": "torch.nn.modules.parameter",
        "__slots__": (),
        "_parameter_type": parameter_type,
        "_tensor_base": tensor_base,
    }
    return (
        type("ParameterList", (ParameterListAdapter, module_type), dict(configuration)),
        type("ParameterDict", (ParameterDictAdapter, module_type), dict(configuration)),
    )
