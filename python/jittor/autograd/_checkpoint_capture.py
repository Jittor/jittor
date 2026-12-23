"""Boundary trees and isolated callable bindings for activation replay."""

import dataclasses
import functools
import types
from contextlib import contextmanager
from contextvars import ContextVar

from jittor_core import Var
from jittor._core.module import Module, _walk_modules


def flatten(value, tensors, memo):
    if isinstance(value, Var):
        key = value.id
        if key not in memo:
            memo[key] = len(tensors)
            tensors.append(value)
        return ("tensor", memo[key])
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = tuple(f.name for f in dataclasses.fields(value) if f.init)
        return ("dataclass", type(value), fields,
                tuple(flatten(getattr(value, f), tensors, memo) for f in fields))
    if isinstance(value, dict):
        return ("dict", type(value), tuple(value),
                tuple(flatten(v, tensors, memo) for v in value.values()))
    if isinstance(value, (tuple, list)):
        return ("sequence", type(value), tuple(flatten(v, tensors, memo) for v in value))
    return ("constant", value)


def unflatten(spec, tensors):
    kind = spec[0]
    if kind == "tensor":
        return tensors[spec[1]]
    if kind == "constant":
        return spec[1]
    if kind == "dict":
        return spec[1](zip(spec[2], (unflatten(s, tensors) for s in spec[3])))
    if kind == "dataclass":
        return spec[1](**dict(zip(spec[2], (unflatten(s, tensors) for s in spec[3]))))
    values = [unflatten(s, tensors) for s in spec[2]]
    if hasattr(spec[1], "_fields"):
        return spec[1](*values)
    return spec[1](values)


def structure(spec):
    """Compare structure without invoking tensor equality on constant leaves."""
    if spec[0] in ("tensor", "constant"):
        return spec[0] if spec[0] == "constant" else spec
    return spec[:-1] + (tuple(structure(s) for s in spec[-1]),)


def _is_user_helper_callable(value):
    if not isinstance(value, (types.FunctionType, functools.partial, types.MethodType)):
        return False
    target = value.func if isinstance(value, functools.partial) else (
        value.__func__ if isinstance(value, types.MethodType) else value
    )
    if not isinstance(target, types.FunctionType):
        return False
    mod = getattr(target, "__module__", None) or ""
    return not mod.startswith(("builtins", "jittor.", "compat.", "numpy."))


def _is_user_object_instance(value):
    if isinstance(value, (Var, Module, type, types.ModuleType,
                          types.FunctionType, types.MethodType,
                          functools.partial, dict, list, tuple, set, frozenset,
                          str, bytes, bytearray, int, float, bool, complex)):
        return False
    if value is None or not hasattr(value, "__dict__"):
        return False
    mod = getattr(type(value), "__module__", None) or ""
    return not mod.startswith(("builtins", "jittor.", "compat.", "numpy.", "torch."))


def _contains_tensor(value, replacements, seen):
    # Keep recursion at module scope: a local recursive function closes over
    # itself and replacements, retaining replay tensors until cyclic GC.
    if isinstance(value, Var):
        return value.id in replacements
    if id(value) in seen:
        return False
    seen.add(id(value))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(_contains_tensor(getattr(value, f.name), replacements, seen)
                   for f in dataclasses.fields(value))
    if isinstance(value, dict):
        return any(_contains_tensor(v, replacements, seen) for v in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_tensor(v, replacements, seen) for v in value)
    if isinstance(value, functools.partial):
        return (_contains_tensor(value.func, replacements, seen)
                or _contains_tensor(value.args, replacements, seen)
                or _contains_tensor(value.keywords, replacements, seen))
    if isinstance(value, types.MethodType):
        return _contains_tensor(value.__func__, replacements, seen)
    if isinstance(value, types.FunctionType):
        if (_contains_tensor(value.__defaults__, replacements, seen)
                or _contains_tensor(value.__kwdefaults__, replacements, seen)):
            return True
        if any(_contains_tensor(c.cell_contents, replacements, seen) for c in value.__closure__ or ()):
            return True
        for name in value.__code__.co_names:
            candidate = value.__globals__.get(name)
            if (isinstance(candidate, (Var, tuple, list, dict))
                    or (dataclasses.is_dataclass(candidate) and not isinstance(candidate, type))
                    or _is_user_helper_callable(candidate)):
                if _contains_tensor(candidate, replacements, seen):
                    return True
    return False


_parameter_shape = ContextVar("checkpoint_managed_parameter_shape", default=None)


@contextmanager
def parameter_materialization_scope(resolve_shape):
    """Keep managed holders visible to hooks during checkpoint replay.

    An integration returns the full logical shape of a managed parameter, or
    None for a regular parameter. The owner's forward hooks must materialize
    the parameter before dispatch. The private replay leaf is visible only
    inside the dispatch, while pre- and post-hooks see the original holder.
    """
    if not callable(resolve_shape):
        raise TypeError("parameter shape resolver must be callable")
    token = _parameter_shape.set(resolve_shape)
    try:
        yield
    finally:
        _parameter_shape.reset(token)


def _dispatch_with_materialized_parameters(owner, dispatch, bindings, initialized):
    def bound(*args, **kwargs):
        saved = []
        try:
            for name, parameter, leaf, shape in bindings:
                if _read_slot(owner, name) is not parameter or tuple(parameter.shape) != shape:
                    raise RuntimeError("checkpoint forward hook did not materialize parameter " + name)
                if id(leaf) not in initialized:
                    leaf.data = parameter.detach().clone()
                    leaf.start_grad()
                    initialized.add(id(leaf))
                saved.append((name, parameter))
                _write_slot(owner, name, leaf)
            return dispatch(*args, **kwargs)
        finally:
            for name, parameter in reversed(saved):
                _write_slot(owner, name, parameter)
    return bound


@contextmanager
def _materialized_dispatches(owners):
    initialized = set()
    saved = []
    missing = object()
    try:
        for owner, bindings in owners.values():
            namespace = vars(owner)
            previous = namespace.get("_dispatch_call", missing)
            namespace["_dispatch_call"] = _dispatch_with_materialized_parameters(
                owner, owner._dispatch_call, bindings, initialized)
            saved.append((namespace, previous))
        yield
    finally:
        for namespace, previous in reversed(saved):
            if previous is missing:
                del namespace["_dispatch_call"]
            else:
                namespace["_dispatch_call"] = previous


def _read_slot(owner, name):
    getter = getattr(owner, "_get_var_slot", None)
    if getter is not None:
        return getter(name)
    owner_vars = vars(owner)
    if name in owner_vars:
        return owner_vars[name]
    values = owner_vars.get("_values")
    if isinstance(values, dict) and name in values:
        return values[name]
    if isinstance(values, list) and name.isdigit() and int(name) < len(values):
        return values[int(name)]
    raise KeyError(name)


def _write_slot(owner, name, value):
    setter = getattr(owner, "_set_var_slot", None)
    if setter is not None:
        setter(name, value)
        return
    owner_vars = vars(owner)
    if name in owner_vars:
        owner_vars[name] = value
        return
    values = owner_vars.get("_values")
    if isinstance(values, dict) and name in values:
        values[name] = value
        return
    if isinstance(values, list) and name.isdigit() and int(name) < len(values):
        values[int(name)] = value
        return
    raise KeyError(name)


class Capture:
    def __init__(self, function, args, kwargs, *, track_modules=False):
        self.modules = [] if track_modules else None
        self.function = function
        self.values = []
        self.memo = {}
        self.spec = flatten((args, kwargs), self.values, self.memo)
        self.slots = []
        self.attr_slots = []
        self.buffer_slots = []
        self._seen = set()
        self._slot_seen = set()
        self._visit(function)
        self._visit(args)
        self._visit(kwargs)

    def _add(self, value):
        flatten(value, self.values, self.memo)

    def _visit(self, value):
        if id(value) in self._seen:
            return
        self._seen.add(id(value))
        if isinstance(value, Var):
            self._add(value)
        elif isinstance(value, Module):
            for owner in _walk_modules(value):
                if self.modules is not None:
                    self.modules.append(owner)
                for name, tensor, role in owner._var_roles():
                    key = (id(owner), name)
                    if key in self._slot_seen or not isinstance(tensor, Var):
                        continue
                    self._slot_seen.add(key)
                    if role == "parameter":
                        self._add(tensor)
                        self.slots.append((owner, name, tensor.id))
                    elif role in ("buffer", "non_persistent_buffer"):
                        self.buffer_slots.append((owner, name, tensor.id, tensor))
        elif dataclasses.is_dataclass(value) and not isinstance(value, type):
            for field in dataclasses.fields(value):
                self._visit(getattr(value, field.name))
        elif isinstance(value, functools.partial):
            self._visit(value.func)
            self._visit(value.args)
            self._visit(value.keywords)
        elif isinstance(value, types.BuiltinMethodType) and isinstance(value.__self__, Module):
            # PyJT exposes Module.__call__ as a bound C function, including
            # super().__call__ wrapped by functools.partial. Its receiver still
            # owns the parameter and buffer slots needed by rematerialization.
            self._visit(value.__self__)
        elif isinstance(value, types.MethodType):
            self._visit(value.__self__)
            self._visit(value.__func__)
        elif isinstance(value, types.FunctionType):
            self._visit(value.__defaults__)
            self._visit(value.__kwdefaults__)
            for cell in value.__closure__ or ():
                self._visit(cell.cell_contents)
            for name in value.__code__.co_names:
                candidate = value.__globals__.get(name)
                if (isinstance(candidate, (Var, Module, tuple, list, dict))
                        or (dataclasses.is_dataclass(candidate) and not isinstance(candidate, type))
                        or _is_user_helper_callable(candidate)
                        or _is_user_object_instance(candidate)):
                    self._visit(candidate)
        elif isinstance(value, dict):
            for item in value.values():
                self._visit(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                self._visit(item)
        elif _is_user_object_instance(value):
            for attr_name, attr_val in vars(value).items():
                key = (id(value), attr_name)
                if isinstance(attr_val, Var):
                    if key not in self._slot_seen:
                        self._slot_seen.add(key)
                        self._add(attr_val)
                        self.slots.append((value, attr_name, attr_val.id))
                else:
                    self._visit(attr_val)
                    # An input or another attribute may have captured every
                    # tensor here already. Each alias still needs rebinding.
                    if (not isinstance(attr_val, Module)
                            and key not in self._slot_seen
                            and _contains_tensor(attr_val, self.memo, set())):
                        self._slot_seen.add(key)
                        self.attr_slots.append((value, attr_name))

    def prepare_buffers(self):
        import jittor as jt

        # A materialized arithmetic copy owns storage even on native clone's
        # sharing path. The replay copy must not alias a mutable live buffer.
        self.buffers = {}
        with jt.no_grad():
            for _, _, key, value in self.buffer_slots:
                if key not in self.buffers:
                    copy = value + jt.zeros_like(value)
                    copy.sync()
                    self.buffers[key] = copy

    def _rebind(self, value, replacements, memo):
        if isinstance(value, Var):
            return replacements.get(value.id, value)
        if id(value) in memo:
            return memo[id(value)]
        if isinstance(value, Module):
            return value
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            if not _contains_tensor(value, replacements, set()):
                return value
            init_kwargs = {
                f.name: self._rebind(getattr(value, f.name), replacements, memo)
                for f in dataclasses.fields(value) if f.init
            }
            rebuilt = type(value)(**init_kwargs)
            for f in dataclasses.fields(value):
                if not f.init and hasattr(value, f.name):
                    object.__setattr__(rebuilt, f.name, self._rebind(getattr(value, f.name), replacements, memo))
            memo[id(value)] = rebuilt
            return rebuilt
        if isinstance(value, (dict, list, tuple)):
            if not _contains_tensor(value, replacements, set()):
                return value
        if isinstance(value, types.MethodType):
            return types.MethodType(self._rebind(value.__func__, replacements, memo), value.__self__)
        if isinstance(value, functools.partial):
            return functools.partial(self._rebind(value.func, replacements, memo),
                                     *self._rebind(value.args, replacements, memo),
                                     **self._rebind(value.keywords or {}, replacements, memo))
        if isinstance(value, types.FunctionType):
            if not _contains_tensor(value, replacements, set()):
                return value
            namespace = dict(value.__globals__)
            def cell(item):
                return (lambda: item).__closure__[0]
            closure = tuple(cell(self._rebind(c.cell_contents, replacements, memo))
                            for c in value.__closure__ or ()) or None
            result = types.FunctionType(value.__code__, namespace, value.__name__,
                                        self._rebind(value.__defaults__, replacements, memo), closure)
            result.__kwdefaults__ = self._rebind(value.__kwdefaults__, replacements, memo)
            memo[id(value)] = result
            for name in value.__code__.co_names:
                if name in value.__globals__:
                    orig = value.__globals__[name]
                    if (isinstance(orig, (Var, tuple, list, dict))
                            or (dataclasses.is_dataclass(orig) and not isinstance(orig, type))
                            or _is_user_helper_callable(orig)):
                        rebound = self._rebind(orig, replacements, memo)
                        if rebound is not orig:
                            namespace[name] = rebound
            return result
        if isinstance(value, dict):
            result = type(value)()
            memo[id(value)] = result
            result.update((k, self._rebind(v, replacements, memo)) for k, v in value.items())
            return result
        if isinstance(value, (tuple, list)):
            parts = [self._rebind(v, replacements, memo) for v in value]
            return type(value)(*parts) if hasattr(value, "_fields") else type(value)(parts)
        return value

    @contextmanager
    def bind_parameters(self, values):
        replacements = {old.id: new for old, new in zip(self.values, values)}
        saved = []
        memo = {}
        managed = {}
        resolve_shape = _parameter_shape.get()
        try:
            for owner, name, key in self.slots:
                original = _read_slot(owner, name)
                leaf = replacements[key]
                shape = resolve_shape(original) if resolve_shape is not None and leaf is not original else None
                if shape is not None:
                    managed.setdefault(id(owner), (owner, []))[1].append((name, original, leaf, tuple(shape)))
                else:
                    saved.append((owner, name, original))
                    _write_slot(owner, name, leaf)
            for owner, name in self.attr_slots:
                previous = _read_slot(owner, name)
                rebound = self._rebind(previous, replacements, memo)
                if rebound is not previous:
                    saved.append((owner, name, previous))
                    _write_slot(owner, name, rebound)
            with _materialized_dispatches(managed):
                yield self._rebind(self.function, replacements, memo)
        finally:
            for owner, name, previous in reversed(saved):
                _write_slot(owner, name, previous)

    @contextmanager
    def replay(self, values):
        import jittor as jt

        replacements = {old.id: new for old, new in zip(self.values, values)}
        saved = []
        memo = {}
        managed = {}
        resolve_shape = _parameter_shape.get()
        try:
            for owner, name, key in self.slots:
                original = _read_slot(owner, name)
                leaf = replacements[key]
                shape = resolve_shape(original) if resolve_shape is not None and leaf is not original else None
                if shape is not None:
                    managed.setdefault(id(owner), (owner, []))[1].append((name, original, leaf, tuple(shape)))
                else:
                    saved.append((owner, name, original))
                    _write_slot(owner, name, leaf)
            for owner, name in self.attr_slots:
                previous = _read_slot(owner, name)
                rebound = self._rebind(previous, replacements, memo)
                if rebound is not previous:
                    saved.append((owner, name, previous))
                    _write_slot(owner, name, rebound)
            # Restore original objects afterwards, including any once-updated
            # running buffers from the first forward. Replay changes only copies.
            with jt.no_grad():
                buffers = {key: value + jt.zeros_like(value) for key, value in self.buffers.items()}
            # A write during forward can replace the buffer holder's native
            # tensor ID. Look up its snapshot using the capture-time ID.
            for owner, name, key, _ in self.buffer_slots:
                saved.append((owner, name, _read_slot(owner, name)))
                _write_slot(owner, name, buffers[key])
            with _materialized_dispatches(managed):
                yield self._rebind(self.function, replacements, memo)
        finally:
            for owner, name, previous in reversed(saved):
                _write_slot(owner, name, previous)
