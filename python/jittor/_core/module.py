"""Native Module ownership, parameter roles and module traversal."""
from typing import List, Tuple
from collections import OrderedDict
from collections.abc import MutableMapping
import weakref
import itertools
import warnings
import numpy as np
from builtins import int as ori_int
import jittor_core as _jittor_core
from jittor_core import Var, ops
_TRY_COLLECT_MODULE_PARAMS = getattr(_jittor_core, "_try_collect_module_params", None)
_FLUSH_AT_MODULE_BOUNDARY = getattr(_jittor_core, "_flush_at_module_boundary", None)
from .hooks import _ModuleBackwardHooks, _RemovableHandle, grad_hooker

#: jittor's flags object and the automatic-replay policy, bound on first use.
#: This module is imported while jittor is still being built up, so neither
#: can be imported at the top.
_FLAGS = None
_auto_replay_for = None
_try_fast_auto_replay = None
_NO_AUTO_FAST = None


class _ModuleCallState:
    """Live call depth without invalidating every Module subclass's type cache."""
    __slots__ = ("depth",)

    def __init__(self):
        self.depth = 0

    def __get__(self, instance, owner=None):
        # Keep the integer view used by native module dispatch and introspection.
        return self.depth


_CALL_STATE = _ModuleCallState()

# This annotation historically refers to the native cast, not builtin bool.
bool = ops.bool


def _uniq(x):
    a = set()
    b = []
    for i in x:
        j = id(i)
        if j not in a:
            a.add(j)
            b.append(i)
    return b


class _WriteThroughDict(dict):
    ''' A dict view of a Module's Var attributes whose item-assignment writes back
    to the owning module. jittor's ``_parameters``/``_buffers`` are properties that
    build a fresh dict each access, so torch/accelerate's idiom
    ``module._parameters[name] = value`` (used by accelerate's
    set_module_tensor_to_device on the from_pretrained meta/low_cpu_mem_usage fast
    path) would write into a throwaway dict and be LOST -> the model keeps its
    construction-time weights instead of the checkpoint's. Writing through to
    ``setattr(owner, name, value)`` makes the assignment actually take effect. '''
    def __init__(self, owner, items):
        super().__init__(items)
        object.__setattr__(self, "_owner", owner)
    def __setitem__(self, k, v):
        super().__setitem__(k, v)
        # Preserve the buffer/persistent classification of the attribute being
        # replaced, so a registered buffer stays a buffer (not reclassified as a
        # trainable parameter) when accelerate reassigns it from the checkpoint.
        old = getattr(self._owner, k, None)
        if old is not None and isinstance(v, Var):
            for _flag in ("is_buffer", "persistent"):
                if hasattr(old, _flag):
                    try: setattr(v, _flag, getattr(old, _flag))
                    except Exception: pass
        owner = self._owner
        owner.__dict__.pop("_jt_var_names", None)
        _bump_var_epoch()
        object.__setattr__(owner, k, v)
    def __delitem__(self, k):
        super().__delitem__(k)
        owner = self._owner
        if hasattr(owner, k):
            owner.__dict__.pop("_jt_var_names", None)
            _bump_var_epoch()
            object.__delattr__(owner, k)


_ROLE_PARAMETER = "parameter"


_ROLE_BUFFER = "buffer"


_ROLE_NON_PERSISTENT_BUFFER = "non_persistent_buffer"


_ROLE_PLAIN = "plain"


_VIEW_ROLES = {
    "parameters": frozenset((_ROLE_PARAMETER,)),
    "buffers": frozenset((_ROLE_BUFFER, _ROLE_NON_PERSISTENT_BUFFER)),
    # Vars a module owns that are neither: a `Conv` bias is one (assigned as a
    # bare attribute), and so is the `weight` a weight_norm hook rewrites. They
    # travel with the module on a device move; torch has no separate category
    # because it never leaves a tensor unregistered.
    "owned": frozenset((_ROLE_PARAMETER, _ROLE_BUFFER, _ROLE_NON_PERSISTENT_BUFFER,
                        _ROLE_PLAIN)),
    "state": frozenset((_ROLE_PARAMETER, _ROLE_BUFFER)),
}


#: How the lazy walk below reads a module's children, keyed by the ``dfs`` its
#: class uses. ``dfs`` is the definition of the traversal and a class may
#: override it; only the implementations listed here are followed lazily, and
#: any other override is left to walk its own subtree (see `_walk`).
_WALK_CHILDREN = {}
_attr_pairs = _jittor_core._module_attr_pairs
_SEQ_DFS = None
_TRAIN_TREE_EPOCH = 0
_VAR_TREE_EPOCH = 0
_EPOCH_CLEAR_CALLBACKS = []


def _bump_train_epoch():
    global _TRAIN_TREE_EPOCH
    _TRAIN_TREE_EPOCH += 1
    for cb in _EPOCH_CLEAR_CALLBACKS:
        cb()


def _bump_var_epoch():
    global _VAR_TREE_EPOCH
    _VAR_TREE_EPOCH += 1
    for cb in _EPOCH_CLEAR_CALLBACKS:
        cb()


def _walk_uncached(module, recurse=True, memo=None):
    todo = [("", module, recurse)]
    ancestors = set()
    while todo:
        prefix, current, descend = todo.pop()
        if descend is None:
            ancestors.remove(id(current))
            continue
        cid = id(current)
        if cid in ancestors:
            continue
        if memo is not None:
            if current in memo:
                continue
            memo.add(current)
        children = _WALK_CHILDREN.get(type(current).dfs)
        if children is None:
            yield from _walk_by_dfs(current, prefix, descend)
            continue
        yield prefix, current
        if descend:
            child_pairs = children(current)
            if type(child_pairs) is list and not child_pairs:
                del child_pairs
                continue
            dot = prefix + "." if prefix else ""
            ancestors.add(cid)
            todo.append(("", current, None))
            for key, child in reversed(child_pairs):
                todo.append((dot + str(key), child, True))
            del child_pairs


def _walk_cached_memo(items, memo):
    for prefix, current in items:
        if current in memo:
            continue
        memo.add(current)
        yield prefix, current


def _walk(module, recurse=True, memo=None):
    """``(prefix, module)`` in ``dfs`` pre-order, produced as it goes."""
    if recurse and type(module).dfs in _WALK_CHILDREN:
        cached_tuple = _walk_cached_tuple(module)
        if cached_tuple is not None:
            if memo is None:
                return iter(cached_tuple)
            return _walk_cached_memo(cached_tuple, memo)
    return _walk_uncached(module, recurse, memo)


def _walk_cached_tuple(module):
    d = module.__dict__
    epoch = _TRAIN_TREE_EPOCH
    cached = d.get("_jt_walk_cache")
    if cached is not None and cached[0] == epoch:
        return cached[1]
    if type(module).dfs not in _WALK_CHILDREN:
        return None
    items = []
    can_cache = True
    todo = [("", module, True)]
    ancestors = set()
    walk_children = _WALK_CHILDREN
    while todo:
        prefix, current, descend = todo.pop()
        if descend is None:
            ancestors.remove(id(current))
            continue
        cid = id(current)
        if cid in ancestors:
            continue
        children = walk_children.get(type(current).dfs)
        if children is None:
            can_cache = False
            items.extend(_walk_by_dfs(current, prefix, descend))
            continue
        items.append((prefix, current))
        if descend:
            child_pairs = children(current)
            if not child_pairs:
                continue
            dot = prefix + "." if prefix else ""
            ancestors.add(cid)
            todo.append(("", current, None))
            for key, child in reversed(child_pairs):
                todo.append((dot + str(key), child, True))
    res = tuple(items)
    if can_cache:
        d["_jt_walk_cache"] = (epoch, res)
    return res


def _walk_modules(module, recurse=True):
    """Yield every reachable module in ``dfs`` pre-order without building prefix strings."""
    todo = [(module, recurse)]
    ancestors = set()
    walk_children = _WALK_CHILDREN
    while todo:
        current, descend = todo.pop()
        if descend is None:
            ancestors.remove(id(current))
            continue
        cid = id(current)
        if cid in ancestors:
            continue
        children = walk_children.get(type(current).dfs)
        if children is None:
            for _, mod in _walk_by_dfs(current, "", descend):
                yield mod
            continue
        yield current
        if descend:
            child_pairs = children(current)
            if type(child_pairs) is list and not child_pairs:
                continue
            ancestors.add(cid)
            todo.append((current, None))
            for _, child in reversed(child_pairs):
                todo.append((child, True))


def _walk_by_dfs(module, prefix, recurse):
    """`_walk` for a subtree whose class overrides ``dfs`` in a way it does not know."""
    visited = []
    names = []
    def callback(parents, k, v, n):
        names.append(str(k))
        visited.append((".".join(([prefix] if prefix else []) + names[1:]), v))
    def callback_leave(parents, k, v, n):
        names.pop()
    module.dfs([], None, callback, callback_leave, recurse)
    return visited

class _ModuleChildren(MutableMapping):
    """Live child registration view; attributes remain the sole value owner."""
    def __init__(self, owner):
        self._owner = weakref.ref(owner)

    def _module(self):
        owner = self._owner()
        if owner is None:
            raise ReferenceError("module registration view has lost its owner")
        return owner

    def __iter__(self):
        attributes = vars(self._module())
        placeholders = attributes.get("_module_none_names", ())
        return iter(tuple(name for name, value in attributes.items()
                          if isinstance(value, Module)
                          or (value is None and name in placeholders)))

    def __len__(self):
        return sum(1 for _ in self)

    def __getitem__(self, name):
        owner = self._module()
        attributes = vars(owner)
        if name not in attributes:
            raise KeyError(name)
        value = attributes[name]
        if isinstance(value, Module) or (value is None and name in
                                        attributes.get("_module_none_names", ())):
            return value
        raise KeyError(name)

    def __setitem__(self, name, value):
        if not isinstance(name, str):
            raise TypeError("module name must be a string")
        if not name or "." in name:
            raise KeyError("module name must be nonempty and cannot contain '.'")
        if value is not None and not isinstance(value, Module):
            raise TypeError("registered child must be a Module or None")
        owner = self._module()
        if value is None:
            vars(owner).setdefault("_module_none_names", set()).add(name)
        setattr(owner, name, value)

    def __delitem__(self, name):
        self[name]
        owner = self._module()
        delattr(owner, name)
        vars(owner).get("_module_none_names", set()).discard(name)

    def __reduce__(self):
        # Detached serialization is a snapshot, not a weak view of a temporary
        # unpickled owner. Module.__setstate__ creates its own live view.
        return dict, (dict(self),)

    def __copy__(self):
        return dict(self)

    def __deepcopy__(self, memo):
        from copy import deepcopy
        result = {}
        memo[id(self)] = result
        for name, value in self.items():
            result[name] = deepcopy(value, memo)
        return result


_EMPTY_HOOK_INFO = {}
_GLOBAL_FORWARD_PRE_HOOKS = OrderedDict()
_GLOBAL_FORWARD_HOOKS = OrderedDict()
_GLOBAL_HOOK_META = {}
_GLOBAL_HOOK_LISTENERS = []


def _notify_global_hook_listeners():
    active = True if (_GLOBAL_FORWARD_PRE_HOOKS or _GLOBAL_FORWARD_HOOKS) else False
    for listener in tuple(_GLOBAL_HOOK_LISTENERS):
        listener(active)


def register_module_forward_pre_hook(hook, *, prepend=False, with_kwargs=False):
    if not callable(hook):
        raise TypeError("forward pre-hook must be callable")
    key = next(Module._hook_serial)
    _GLOBAL_FORWARD_PRE_HOOKS[key] = hook
    if with_kwargs:
        _GLOBAL_HOOK_META[key] = {"with_kwargs": True}
    if prepend:
        _GLOBAL_FORWARD_PRE_HOOKS.move_to_end(key, last=False)
    _notify_global_hook_listeners()

    def _remove():
        _GLOBAL_FORWARD_PRE_HOOKS.pop(key, None)
        _GLOBAL_HOOK_META.pop(key, None)
        _notify_global_hook_listeners()

    return _RemovableHandle(_remove, key)


def register_module_forward_hook(hook, *, prepend=False, with_kwargs=False, always_call=False):
    if not callable(hook):
        raise TypeError("forward hook must be callable")
    key = next(Module._hook_serial)
    _GLOBAL_FORWARD_HOOKS[key] = hook
    if with_kwargs or always_call:
        _GLOBAL_HOOK_META[key] = {
            "with_kwargs": True if with_kwargs else False,
            "always_call": True if always_call else False,
        }
    if prepend:
        _GLOBAL_FORWARD_HOOKS.move_to_end(key, last=False)
    _notify_global_hook_listeners()

    def _remove():
        _GLOBAL_FORWARD_HOOKS.pop(key, None)
        _GLOBAL_HOOK_META.pop(key, None)
        _notify_global_hook_listeners()

    return _RemovableHandle(_remove, key)


class _ModuleVars(MutableMapping):
    """Live parameter/buffer view stored in ``__dict__``; attributes own values."""

    def __init__(self, owner, kind):
        self._owner = weakref.ref(owner)
        self._kind = kind

    def _module(self):
        owner = self._owner()
        if owner is None:
            raise ReferenceError("module registration view has lost its owner")
        return owner

    def _entries(self):
        return self._module()._named_vars(self._kind, recurse=False, remove_duplicate=False)

    def __iter__(self):
        return iter(tuple(name for name, _ in self._entries()))

    def __len__(self):
        return len(self._entries())

    def __getitem__(self, name):
        for key, value in self._entries():
            if key == name:
                return value
        raise KeyError(name)

    def __setitem__(self, name, value):
        owner = self._module()
        attrs = vars(owner)
        if self._kind == "parameters":
            attrs.setdefault("_parameter_names", set()).add(name)
            attrs.setdefault("_non_parameter_names", set()).discard(name)
            attrs.setdefault("_buffer_names", set()).discard(name)
            attrs.setdefault("_non_persistent_buffer_names", set()).discard(name)
        else:
            attrs.setdefault("_buffer_names", set()).add(name)
            attrs.setdefault("_parameter_names", set()).discard(name)
            attrs.setdefault("_non_parameter_names", set()).discard(name)
            old = attrs.get(name)
            if old is not None and isinstance(value, Var):
                for flag in ("is_buffer", "persistent"):
                    if hasattr(old, flag):
                        try:
                            setattr(value, flag, getattr(old, flag))
                        except Exception:
                            pass
        attrs.pop("_jt_var_names", None)
        _bump_var_epoch()
        if self._kind == "parameters":
            owner._set_var_slot(name, value)
        else:
            object.__setattr__(owner, name, value)

    def __delitem__(self, name):
        self[name]
        owner = self._module()
        attrs = vars(owner)
        attrs.pop("_jt_var_names", None)
        _bump_var_epoch()
        if self._kind == "parameters":
            owner._del_var_slot(name)
            attrs.get("_parameter_names", set()).discard(name)
        else:
            attrs.pop(name, None)
            attrs.get("_buffer_names", set()).discard(name)
            attrs.get("_non_persistent_buffer_names", set()).discard(name)

    def copy(self):
        return dict(self)

    def __reduce__(self):
        return dict, (dict(self),)

    def __copy__(self):
        return dict(self)

    def __deepcopy__(self, memo):
        from copy import deepcopy
        result = {}
        memo[id(self)] = result
        for name, value in self.items():
            result[name] = deepcopy(value, memo)
        return result

    def __repr__(self):
        return repr(dict(self))


class Module:
    def __init__(self, *args, **kw):
        # Some consumers access __dict__ directly after super().__init__.
        self._modules
        self._parameters
        self._buffers

    def __getstate__(self):
        state = vars(self).copy()
        for key in ("_modules", "_parameters", "_buffers"):
            if key in state:
                state[key] = None
        for key in ("_jt_child_pairs", "_jt_var_names", "_jt_train_fast_state",
                    "_jt_walk_cache", "_jt_var_mods_cache"):
            state.pop(key, None)
        return state

    def __setstate__(self, state):
        d = vars(self)
        d.update(state)
        d.pop("_jt_child_pairs", None)
        d.pop("_jt_var_names", None)
        d.pop("_jt_train_fast_state", None)
        d.pop("_jt_walk_cache", None)
        d.pop("_jt_var_mods_cache", None)
        _bump_train_epoch()
        _bump_var_epoch()
        for key in ("_modules", "_parameters", "_buffers"):
            if key in state:
                d.pop(key, None)
                getattr(self, key)
    def execute(self, *args, **kw):
        ''' Executes the module computation.

        Raises NotImplementedError if the subclass does not override the method.
        '''
        raise NotImplementedError("Please implement 'execute' method of "+str(type(self)))

    def __call__(self, *args, **kw):
        # Hooks are per-INSTANCE and are consulted here, so registering one no
        # longer rewrites the class. See ``_hooks``.
        if self._has_hooks():
            # Hooked roots are still roots: their children must not start
            # independent automatic replays. A child replay can skip Python
            # forward wrappers installed by the parent to collect outputs.
            depth = _CALL_STATE.depth
            _CALL_STATE.depth = depth + 1
            try:
                return self.__hooked_call__(*args, **kw)
            finally:
                _CALL_STATE.depth = depth
        # A submodule of a call already running is part of that call's graph,
        # not a graph of its own, so only the outermost call consults the
        # policy. Ordering matters for cost: this branch is taken by every
        # submodule -- 56 of the 57 module calls in an 8-layer transformer
        # forward -- and it has to stay one attribute read and a jump.
        if _CALL_STATE.depth:
            res = self._dispatch_call(*args, **kw)
            flush = _FLUSH_AT_MODULE_BOUNDARY
            flags = _FLAGS
            if (
                flush is not None
                and flags is not None
                and flags.async_execution
                and flags.use_cuda
            ):
                flush()
            return res
        flags = _FLAGS
        if flags is None:
            # Bound on first use, not imported at the top: this module is
            # imported while jittor itself is still being built up.
            import jittor
            flags = globals()["_FLAGS"] = jittor.flags
            gr_mod = __import__("jittor._runtime.graph_replay", fromlist=["x"])
            globals()["_auto_replay_for"] = gr_mod.auto_replay_for
            globals()["_try_fast_auto_replay"] = gr_mod.try_fast_auto_replay
            globals()["_NO_AUTO_FAST"] = gr_mod._NO_AUTO_FAST
        # The depth is kept with the policy off too: submodules at depth 1
        # are what the native module call takes without the Python dispatch
        # (see `shortcut` in py_module_call.cc), and with the depth left at 0
        # every one of BERT-base's 218 module calls went through it: its
        # inference graph took 4.1 ms of host time to build, 3.6 with the
        # depth kept.
        if flags.auto_graph_replay:
            fast_res = _try_fast_auto_replay(self, args, kw)
            if fast_res is not _NO_AUTO_FAST:
                return fast_res
            replay = _auto_replay_for(self, args, kw)
        else:
            replay = None
        _CALL_STATE.depth = 1
        try:
            if replay is not None:
                return replay(*args, **kw)
            res = self._dispatch_call(*args, **kw)
            flush = _FLUSH_AT_MODULE_BOUNDARY
            if flush is not None and flags.async_execution and flags.use_cuda:
                flush()
            return res
        finally:
            _CALL_STATE.depth = 0

    def _dispatch_call(self, *args, **kw):
        """What ``__call__`` runs once the hooks have had their say.

        This, not ``__call__``, is the seam the torch compatibility layer
        replaces, so its dispatch (an instance-level ``forward``, fsdp,
        execution pipelining) keeps running INSIDE the hooks -- which is where
        it ran when a hook was installed by swapping ``cls.__call__``.
        """
        return self.execute(*args, **kw)
    def __repr__(self):
        return self.__str__()
    def _get_name(self):
        return self.__class__.__name__

    def dfs(self, parents, k, callback, callback_leave=None, recurse=True):
        ''' An utility function to traverse the module. '''
        # One pass over ``__dict__`` rather than two. The count handed to the
        # callback and the set the recursion walks are the same children, and
        # this runs once per module on every parameters(), state_dict() and
        # named_modules() call -- the hottest Python in a training step, where a
        # module tree is walked more than once per iteration. ``ModuleList``
        # already overrides dfs in exactly this shape.
        children = _module_children(self)
        ret = callback(parents, k, self, len(children))
        if ret == False: return
        if recurse:
            parents.append(self)
            for key, value in children:
                value.dfs(parents, key, callback, callback_leave)
            parents.pop()
        if callback_leave:
            # ``k`` names this module. The previous loop bound its own key to the
            # same name, leaving the last entry of ``__dict__`` here instead.
            callback_leave(parents, k, self, len(children))

    def __str__(self):
        ss = []
        def callback(parents, k, v, n):
            # indent key:class_name(extra_repr)
            k = f"{k}: " if k is not None else ""
            s = f"{' '*(len(parents)*4)}{k}{v.__class__.__name__}"
            if n:
                s += '('
            else:
                s += f"({v.extra_repr()})"
            ss.append(s)
        def callback_leave(parents, k, v, n):
            if n:
                ss.append(' '*(len(parents)*4)+')')
        self.dfs([], None, callback, callback_leave)
        return "\n".join(ss)

    def _cached_var_names(self):
        d = self.__dict__
        names = d.get("_jt_var_names")
        if names is not None:
            return names
        pairs = _attr_pairs(d, Var)
        if pairs is None:
            pairs = [(k, v) for k, v in d.items() if isinstance(v, Var)]
        if not pairs:
            d["_jt_var_names"] = ()
            return ()
        buffer_names = d.get("_buffer_names", ())
        parameter_names = d.get("_parameter_names", ())
        names = tuple(
            k for k, _ in pairs
            if (not (type(k) is str and k[:1] == "_")
                or k in buffer_names
                or k in parameter_names)
        )
        d["_jt_var_names"] = names
        return names

    def _var_attrs(self):
        ''' The ``(key, Var)`` attributes this module owns, in declaration order.

        The one place that says where a module keeps its Vars. ``ParameterList``
        keeps them in ``self.params`` and overrides this; every traversal used to
        carry its own ``if isinstance(v, ParameterList): dc = v.params``.
        '''
        d = self.__dict__
        names = self._cached_var_names()
        if not names:
            return ()
        return [(k, d[k]) for k in names if k in d and isinstance(d[k], Var)]

    def _get_var_slot(self, name):
        attrs = self.__dict__
        if name in attrs:
            return attrs[name]
        raise KeyError(name)

    def _set_var_slot(self, name, value):
        attrs = self.__dict__
        if name not in attrs or not isinstance(attrs.get(name), Var) or not isinstance(value, Var):
            attrs.pop("_jt_var_names", None)
            _bump_var_epoch()
        object.__setattr__(self, name, value)

    def _del_var_slot(self, name):
        attrs = self.__dict__
        attrs.pop("_jt_var_names", None)
        _bump_var_epoch()
        attrs.pop(name, None)

    def _var_roles(self):
        ''' Classify every Var this module owns: ``[(key, var, role)]``.

        The single definition of "is this a parameter, a buffer, or neither".

        Registration is by NAME (``_buffer_names`` / ``_non_persistent_buffer_names``
        / ``_non_parameter_names``, the sets ``register_buffer`` and ``__setattr__``
        maintain) because a name survives what a per-Var tag does not: from_pretrained's
        dtype cast REPLACES the Var behind an attribute, and the fresh one carries no
        tag. The per-Var ``is_buffer``/``persistent`` tags are still honoured, for
        modules that set them directly.
        '''
        d = self.__dict__
        param_override = d.get("_torch_parameter_mapping_override")
        buffer_names = d.get("_buffer_names")
        non_persistent = d.get("_non_persistent_buffer_names")
        non_parameters = d.get("_non_parameter_names")
        if (param_override is None and not buffer_names
                and not non_persistent and not non_parameters
                and type(self)._var_attrs is Module._var_attrs):
            names = d.get("_jt_var_names")
            if names is None:
                names = self._cached_var_names()
            if not names:
                return ()
            out = []
            for key in names:
                var = d.get(key)
                if var is not None and isinstance(var, Var):
                    attrs = var.__dict__
                    if not attrs:
                        out.append((key, var, _ROLE_PARAMETER))
                    elif attrs.get("is_buffer") is True:
                        out.append((key, var,
                                    _ROLE_NON_PERSISTENT_BUFFER if attrs.get("persistent") is False
                                    else _ROLE_BUFFER))
                    elif attrs.get("persistent") is False:
                        out.append((key, var, _ROLE_NON_PERSISTENT_BUFFER))
                    else:
                        out.append((key, var, _ROLE_PARAMETER))
            return out
        if type(self)._var_attrs is Module._var_attrs:
            names = self._cached_var_names()
            if not names and param_override is None:
                return ()
            var_pairs = ((k, d[k]) for k in names if k in d and isinstance(d[k], Var))
        else:
            var_pairs = self._var_attrs()
            if not var_pairs and param_override is None:
                return ()
        if not buffer_names:
            buffer_names = ()
        if not non_persistent:
            non_persistent = ()
        if not non_parameters:
            non_parameters = ()
        # A second attribute pointing at a Var that register_buffer() already named
        # is an ALIAS of that buffer -- not a second buffer, and not a parameter.
        # torch has no such case at all: only the _buffers entry counts there.
        registered = ({id(d[n]) for n in buffer_names if isinstance(d.get(n), Var)}
                      if buffer_names else ())
        out = []
        if param_override is not None:
            for key, var in param_override.items():
                if isinstance(var, Var):
                    out.append((key, var, _ROLE_PARAMETER))
        for key, var in var_pairs:
            attrs = var.__dict__
            if key in buffer_names:
                role = (_ROLE_NON_PERSISTENT_BUFFER if key in non_persistent
                        else _ROLE_BUFFER)
            elif key in non_parameters:
                role = _ROLE_PLAIN
            elif attrs.get("is_buffer") is True:
                if id(var) in registered:
                    role = _ROLE_PLAIN
                elif attrs.get("persistent") is False:
                    role = _ROLE_NON_PERSISTENT_BUFFER
                else:
                    role = _ROLE_BUFFER
            elif attrs.get("persistent") is False:
                role = _ROLE_NON_PERSISTENT_BUFFER
            elif param_override is not None:
                continue
            else:
                role = _ROLE_PARAMETER
            out.append((key, var, role))
        return out

    def _named_vars(self, kind="parameters", recurse=True, remove_duplicate=True):
        ''' One traversal of the module tree; every public view is a filter over it.

        :param kind: which roles to report -- ``"parameters"``, ``"buffers"`` or
            ``"state"`` (see ``_VIEW_ROLES``).
        :param remove_duplicate: keep only the FIRST name of a Var reachable under
            several names. That is torch's rule for parameters()/named_parameters()/
            named_buffers(), and it has to be by object identity: de-duplicating by
            name (which ``named_parameters`` did) does not de-duplicate a tied weight
            at all, since its two names differ. ``state_dict`` passes False, because
            torch writes a tied weight under every name it is registered as -- and
            de-duplicating there made the surviving key depend on ``__dict__`` order.

        The name is built from the traversal path and is NOT written back to the Var.
        parameters() and state_dict() used to call ``p.name(...)`` when the path they
        happened to be walking was longer than the name already stored, so a query
        mutated the model and the resulting checkpoint keys depended on which level
        of the tree someone had called parameters() from first.
        '''
        return list(self._iter_named_vars(kind, recurse, remove_duplicate))

    def _iter_named_vars(self, kind="parameters", recurse=True, remove_duplicate=True):
        ''' `_named_vars` as a generator, for a caller that may stop early. '''
        roles = _VIEW_ROLES[kind]
        seen = set() if remove_duplicate else None
        if recurse:
            d = self.__dict__
            epoch_key = (_TRAIN_TREE_EPOCH, _VAR_TREE_EPOCH)
            cached_mods = d.get("_jt_var_mods_cache")
            if cached_mods is not None and cached_mods[0] == epoch_key:
                walk_items = cached_mods[1]
            else:
                walk_all = _walk_cached_tuple(self)
                if walk_all is not None:
                    default_va = Module._var_attrs
                    default_vr = Module._var_roles
                    walk_items = tuple(
                        (pfx, mod) for pfx, mod in walk_all
                        if (type(mod)._var_attrs is not default_va
                            or type(mod)._var_roles is not default_vr
                            or mod.__dict__.get("_torch_parameter_mapping_override") is not None
                            or mod._cached_var_names())
                    )
                    d["_jt_var_mods_cache"] = (epoch_key, walk_items)
                else:
                    walk_items = _walk(self, True)
        else:
            walk_items = _walk(self, False)
        if recurse and isinstance(walk_items, tuple):
            ep_t, ep_v = epoch_key
            done_prefixes = set()
            for prefix, module in walk_items:
                if _TRAIN_TREE_EPOCH != ep_t or _VAR_TREE_EPOCH != ep_v:
                    for l_prefix, l_module in _walk(self, True):
                        if l_prefix in done_prefixes:
                            continue
                        done_prefixes.add(l_prefix)
                        for key, var, role in l_module._var_roles():
                            if role not in roles: continue
                            if seen is not None:
                                if id(var) in seen: continue
                                seen.add(id(var))
                            leaf = key if type(key) is str else str(key)
                            yield (l_prefix + "." + leaf if l_prefix else leaf, var)
                    return
                done_prefixes.add(prefix)
                for key, var, role in module._var_roles():
                    if role not in roles: continue
                    if seen is not None:
                        if id(var) in seen: continue
                        seen.add(id(var))
                    leaf = key if type(key) is str else str(key)
                    yield (prefix + "." + leaf if prefix else leaf, var)
            return
        for prefix, module in walk_items:
            for key, var, role in module._var_roles():
                if role not in roles: continue
                if seen is not None:
                    if id(var) in seen: continue
                    seen.add(id(var))
                leaf = key if type(key) is str else str(key)
                yield (prefix + "." + leaf if prefix else leaf, var)

    def _iter_param_vars(self, recurse=True):
        ''' Fast generator yielding deduplicated parameter Vars without building name strings. '''
        seen = set()
        default_roles = Module._var_roles
        default_attrs = Module._var_attrs
        param_role = _ROLE_PARAMETER
        for module in _walk_modules(self, recurse):
            mtype = type(module)
            if mtype._var_roles is default_roles and mtype._var_attrs is default_attrs:
                d = module.__dict__
                if (not d.get("_buffer_names") and not d.get("_non_parameter_names")
                        and d.get("_torch_parameter_mapping_override") is None):
                    parameter_names = d.get("_parameter_names", ())
                    for k, v in d.items():
                        if isinstance(v, Var):
                            if type(k) is str and k[:1] == "_" and k not in parameter_names:
                                continue
                            vd = v.__dict__
                            if vd.get("is_buffer") is True or vd.get("persistent") is False:
                                continue
                            vid = id(v)
                            if vid not in seen:
                                seen.add(vid)
                                yield v
                    continue
            for _, var, role in module._var_roles():
                if role != param_role:
                    continue
                vid = id(var)
                if vid not in seen:
                    seen.add(vid)
                    yield var

    def _collect_param_vars_fast(self, recurse=True, leaf_reg=None, dict_attrs=None):
        """Fast C++ parameter collection; returns list, (list, unregistered), or None."""
        fn = _TRY_COLLECT_MODULE_PARAMS
        if fn is None:
            return None
        return fn(self, True if recurse else False, Module, Module.dfs, _SEQ_DFS,
                  Module._var_roles, Module._var_attrs, leaf_reg, dict_attrs)

    def parameters(self, recurse=True) -> List:
        ''' Returns a list of module parameters.

        A Var reachable under more than one name (a tied weight) is returned once.

        ----------------

        Example::

            >>> net = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 2))
            >>> for name, p in net.named_parameters():
            ...     print(name)
            ...
            0.weight
            0.bias
            2.weight
            2.bias
        '''
        fast = self._collect_param_vars_fast(recurse, None)
        if fast is not None:
            return fast
        return [v for _, v in self._named_vars("parameters", recurse)]

    def state_dict(self, to=None, recurse=True, destination=None, prefix="",
                   keep_vars=None):
        ''' Returns a dictionary containing
        Jittor Var of the module and its descendants.

        Args:
            to: target type of var, canbe None or 'numpy' or 'torch'
            destination: optional mapping to write the entries into and return,
                matching ``torch.nn.Module.state_dict``. Wrapper modules such as
                ms-swift's tuners forward this through to the wrapped model.
            prefix: string prepended to every key, also matching Torch.
            keep_vars: Torch detaches its tensors when this is ``False``. Jittor
                has always returned live ``Var`` objects, so the default stays
                ``None`` (historical behaviour) and only an explicit ``False``
                detaches.

        Return:
            dictionary of module's states.

        Example::

            import jittor as jt
            from jittor.models import resnet50
            jittor_model = resnet50()
            dict = jittor_model.state_dict()
            jittor_model.load_state_dict(dict)

        Example2(export Jittor params to PyTorch)::

            import jittor as jt
            from jittor.models import resnet50
            jittor_model = resnet50()
            import torch
            from torchvision.models import resnet50
            torch_model = resnet50()
            torch_model.load_state_dict(jittor_model.state_dict(to="torch"))

        '''
        # A tied weight is written under EVERY name it is registered as, like
        # torch. De-duplicating by id kept only whichever name ``__dict__`` order
        # happened to reach first, so the checkpoint silently lost the other key.
        from collections import OrderedDict as _OrderedDict
        ps = _OrderedDict(self._named_vars("state", recurse, remove_duplicate=False))
        if keep_vars is False:
            for k, v in ps.items():
                if isinstance(v, Var) and not getattr(type(v), "_torch_uninitialized", False):
                    ps[k] = v.detach()
        if to == "numpy":
            for k,v in ps.items():
                if isinstance(v, Var):
                    ps[k] = v.numpy()
        elif to == "torch":
            import torch
            for k,v in ps.items():
                if isinstance(v, Var):
                    # from_numpy, not torch.Tensor(...): the latter is
                    # torch.FloatTensor, so it casts EVERY entry to float32.
                    # A state dict carries integer and bool buffers as well as
                    # float weights -- num_batches_tracked, attention masks,
                    # quantisation zero-points -- and load_state_dict on the
                    # torch side then either rejects them or silently keeps the
                    # float copy. from_numpy preserves the dtype, and the array
                    # v.numpy() returns is already a fresh copy, so sharing its
                    # storage costs nothing.
                    ps[k] = torch.from_numpy(v.numpy())
        if prefix:
            ps = _OrderedDict((prefix + k, v) for k, v in ps.items())
        if destination is not None:
            destination.update(ps)
            ps = destination
        if isinstance(ps, _OrderedDict):
            meta = getattr(ps, "_metadata", None)
            if not isinstance(meta, _OrderedDict):
                meta = _OrderedDict()
                ps._metadata = meta
            for mod_name, mod in _walk(self, recurse):
                meta_key = (prefix + mod_name) if mod_name else prefix[:-1]
                meta[meta_key] = {"version": getattr(mod, "_version", 1)}
        from .state_dict_hooks import apply_post
        return apply_post(self, ps, prefix, recurse)

    def _register_state_dict_hook(self, hook):
        """Register an export post-hook that may return a replacement mapping."""
        from .state_dict_hooks import register
        return register(self, "_state_dict_hooks", hook, allow_return=True)

    def register_state_dict_post_hook(self, hook):
        """Register a child-before-parent export hook; it must return None."""
        from .state_dict_hooks import register
        return register(self, "_state_dict_hooks", hook, allow_return=False)

    def _register_load_state_dict_pre_hook(self, hook, with_module=False):
        """Register a load pre-hook, optionally passing the owning module."""
        from .state_dict_hooks import register
        return register(self, "_load_state_dict_pre_hooks", hook,
                        with_module=with_module)

    def register_load_state_dict_pre_hook(self, hook):
        """Register a hook that edits copied checkpoint state before loading."""
        return self._register_load_state_dict_pre_hook(hook, with_module=True)

    def register_load_state_dict_post_hook(self, hook):
        """Register a hook called after load_state_dict with (module, incompatible_keys)."""
        from .state_dict_hooks import register
        return register(self, "_load_state_dict_post_hooks", hook)

    @staticmethod
    def _state_dict_hook_scope(enabled):
        """Scope hook execution for internal namespace checks and native loads."""
        from .state_dict_hooks import scope
        return scope(enabled)

    def _prepare_load_state_dict(self, state, strict=True):
        from .state_dict_hooks import prepare_load
        return prepare_load(self, state, strict)

    def named_parameters(self, recurse=True) -> List[Tuple[str, Var]]:
        ''' Returns a list of module parameters and their names.

        The same Vars ``parameters()`` returns, in the same order, each under the
        first name the traversal reaches it by. The two used to disagree: this one
        de-duplicated by NAME, which does not de-duplicate a tied weight at all,
        so a model whose embedding and output projection share a weight reported
        one parameter count to the optimizer and a larger one here.

        ----------------

        Example::

            >>> net = nn.Linear(2, 5)
            >>> net.named_parameters()
            [('weight', jt.Var([[ 0.5964666  -0.3175258 ]
            [ 0.41493994 -0.66982657]
            [-0.32677156  0.49614117]
            [-0.24102807 -0.08656466]
            [ 0.15868133 -0.12468725]], dtype=float32)),
            ('bias', jt.Var([-0.38282675  0.36271113 -0.7063226   0.02899247  0.52210844], dtype=float32))]

        '''
        return self._named_vars("parameters", recurse)

    def load_state_dict(self, params) -> None:
        '''
        Loads the module's parameters from a dictionary.
        '''
        params, _, _, errors = self._prepare_load_state_dict(params)
        if errors:
            raise RuntimeError("\n".join(errors))
        self.load_parameters(params)

    def _load_from_state_dict(self, state, prefix="", *args, **kw):
        if len(prefix):
            new_state = {}
            for k,v in state.items():
                if k.startswith(prefix):
                    new_state[k[len(prefix):]] = v
            state = new_state
        self.load_state_dict(state)

    def cuda(self, device=None):
        '''Move every parameter and buffer to a CUDA device, in place.'''
        return self._move_to_accelerator("cuda", device)

    def npu(self, device=None):
        '''Move every parameter and buffer to an NPU device, in place.'''
        return self._move_to_accelerator("npu", device)

    def cpu(self):
        '''Move every parameter and buffer to CPU memory, in place.'''
        return self._apply_owned_vars(lambda value: value.cpu())

    def to(self, *args, **kwargs):
        '''Move and/or cast every parameter and buffer in place.'''
        from jittor.ops.tensor_protocol import _accelerator_index, _device_spec, _parse_to
        device, dtype, copy = _parse_to(args, kwargs)
        if dtype is not None and dtype not in (
            "float16", "bfloat16", "float32", "float64", "complex64", "complex128"
        ):
            raise TypeError(
                "Module.to() only accepts floating point or complex dtypes, got %r"
                % (dtype,))
        if device is None and dtype is None and not copy:
            return self
        if device is not None:
            kind, _ = _device_spec(device)
            if kind in ("cuda", "npu"):
                self._validate_accelerator_target(kind, device)

        def _convert(value):
            target_dtype = dtype
            if target_dtype is not None and not (value.is_floating_point() or value.is_complex()):
                target_dtype = None
            if device is None and target_dtype is None and not copy:
                return value
            if target_dtype in ("float16", "bfloat16") and value.is_complex():
                casted = value.cast("float32").cast(target_dtype)
                return casted if device is None else casted.to(device=device)
            return value.to(device=device, dtype=target_dtype, copy=copy)

        return self._apply_owned_vars(_convert)

    def _apply_owned_vars(self, fn):
        values = self._named_vars("owned")
        seen = set()
        for _, value in values:
            if id(value) in seen:
                continue
            seen.add(id(value))
            was_stopped = value.is_stop_grad()
            moved = fn(value)
            if moved is not value:
                if was_stopped and not moved.is_stop_grad():
                    moved = moved.stop_grad()
                elif (not was_stopped) and moved.is_stop_grad():
                    moved = moved.start_grad()
                # Module moves and casts rebind each owned Var in place without
                # writing through a registered view into its former base.
                value._rebind_detached(moved)
        return self

    @staticmethod
    def _validate_accelerator_target(method, device):
        import jittor as jt
        from jittor.ops.tensor_protocol import _accelerator_index
        idx = _accelerator_index(None, device, expected_kind=method) if device is not None else None
        if method == "npu":
            if not getattr(jt.compiler, "has_acl", False):
                raise RuntimeError("NPU backend is unavailable")
        elif method == "cuda":
            if getattr(jt.compiler, "has_acl", False) or not getattr(jt, "has_cuda", False):
                raise RuntimeError("CUDA backend is unavailable")
        count_fn = getattr(jt.core, "get_device_count", None)
        count = ori_int(count_fn()) if count_fn is not None else 0
        if count <= 0:
            raise RuntimeError("%s backend is unavailable" % method.upper())
        if idx is not None and not (0 <= idx < count):
            raise RuntimeError(
                "Invalid %s device index %d; visible device count is %d"
                % (method.upper(), idx, count))

    def _move_to_accelerator(self, method, device):
        self._validate_accelerator_target(method, device)
        return self._apply_owned_vars(lambda value: getattr(value, method)(device))

    def modules(self) -> List:
        ''' Returns a list of sub-modules in the module recursively.

        ----------------

        Example::

            >>> net = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 2))
            >>> net.modules()
            [Sequential(
                0: Linear(2, 10, float32[10,], None)
                1: relu()
                2: Linear(10, 2, float32[2,], None)
            ), Linear(2, 10, float32[10,], None), relu(), Linear(10, 2, float32[2,], None)]
        '''
        ms = []
        def callback(parents, k, v, n):
            if isinstance(v, Module):
                ms.append(v)
        self.dfs([], None, callback, None)
        return _uniq(ms)

    def named_modules(self):
        ''' Returns a list of sub-modules and their names recursively.

        ----------------

        Example::

            >>> net = nn.Sequential(nn.Linear(2, 10), nn.ReLU(), nn.Linear(10, 2))
            >>> net.named_modules()
            [('', Sequential(
                0: Linear(2, 10, float32[10,], None)
                1: relu()
                2: Linear(10, 2, float32[2,], None)
            )), ('0', Linear(2, 10, float32[10,], None)), ('1', relu()), ('2', Linear(10, 2, float32[2,], None))]
        '''
        return list(self._iter_named_modules())

    def _iter_named_modules(self, memo=None):
        ''' `named_modules` as a generator, for a caller that may stop early. '''
        for name, module in _walk(self, memo=memo):
            if isinstance(module, Module):
                yield name, module

    def add_module(self, name, module):
        setattr(self, name ,module)
        return self

    def register_module(self, name, module):
        """Torch's public spelling for adding or replacing a child module."""
        return self.add_module(name, module)

    @property
    def _modules(self):
        attributes = vars(self)
        view = attributes.get("_modules")
        if not isinstance(view, _ModuleChildren) or view._owner() is not self:
            view = attributes["_modules"] = _ModuleChildren(self)
        return view

    @property
    def _parameters(self):
        # This module's own parameters, keyed by attribute name -- torch's
        # ``_parameters``. Stored as a live weakref view in ``__dict__`` so
        # direct ``__dict__["_parameters"]`` readers and write-through
        # assignments both stay coherent with module attributes.
        attributes = vars(self)
        view = attributes.get("_parameters")
        if not isinstance(view, _ModuleVars) or view._owner() is not self:
            view = attributes["_parameters"] = _ModuleVars(self, "parameters")
        return view

    def requires_grad_(self, requires_grad=True):
        ''' Sets requires_grad for all parameters and sub-modules.

        torch semantics: this toggles every PARAMETER leaf's ``requires_grad`` and
        does NOT gate the module's forward. The previous jittor behavior of running
        the whole forward under ``no_grad`` whenever the module flag was False is
        incompatible with the freeze-then-unfreeze-a-subset pattern used by LoRA /
        adapters (peft freezes the base model with ``requires_grad_(False)`` and then
        re-enables only the adapter params): wrapping the forward in ``no_grad``
        severs the autograd graph, so the re-enabled adapter params -- and any
        upstream trainable tensors -- receive zero gradient. Toggling the leaves
        instead keeps frozen weights frozen while letting gradients flow through the
        module to whatever is still trainable.
        '''
        self._requires_grad = requires_grad
        # propagate to every parameter leaf (recurse through sub-modules), matching
        # torch.nn.Module.requires_grad_.
        for p in self.parameters():
            p.requires_grad = requires_grad
        return self

    #: Hook ids come from one counter, so a handle names exactly one hook even
    #: after everything around it has been removed.
    _hook_serial = itertools.count()

    def _hooks(self, name, create=False):
        """This INSTANCE's ordered hook table for ``name``.

        Hooks used to be single attributes (``self.__fhook__ = func``), and
        installing one called ``_place_hooker``, which swapped ``__call__`` and
        ``__hooked_call__`` **on the class**. Four things followed, none of them
        announced:

        * a second ``register_forward_hook`` **replaced** the first. accelerate,
          peft and transformers all register several hooks on one module and
          rely on torch's ordered dict; the earlier ones simply stopped
          existing.
        * ``prepend`` and ``always_call`` were accepted and ignored, so a caller
          who asked for ordering got registration order, silently.
        * the swap was **class-level and permanent**: hooking one ``Linear``
          put every ``Linear`` in the process on the hook path forever, and
          ``handle.remove()`` could not undo it because it only deleted the
          attribute the wrapper looks for.
        * the guard was ``hasattr(cls, "__hooked__")``, which walks the MRO, so
          whether a subclass installed its own wrapper depended on whether some
          base had been hooked first.

        The table lives in ``__dict__`` directly: ``Module.__setattr__``
        classifies assignments into parameters and buffers, and a hook table is
        neither.
        """
        d = self.__dict__.get(name)
        if d is None and create:
            d = OrderedDict()
            self.__dict__[name] = d
            # Every hook table is created here and only here, so this is the
            # one place that has to remember a module ever had one. Written
            # through __dict__ because Module.__setattr__ classifies
            # assignments into parameters and buffers, and this is neither.
            self.__dict__["_hook_table_created"] = True
        return d

    #: Set once, on the module that first creates a hook table. Never cleared:
    #: removing a hook leaves it True, which only costs that module the
    #: lookups below. Clearing it would be the unsafe direction -- a module
    #: that still has hooks would stop running them.
    _hook_table_created = False

    #: How many module calls are on the stack. Class-level, not per instance:
    #: it is a property of the call stack, not of any module.
    # Rebinding an attribute on Module invalidates attribute lookup caches for
    # all its subclasses. A forward changes only the shared state's depth.
    _call_depth = _CALL_STATE

    def _has_hooks(self):
        # `__call__` asks this for every module of every forward, and almost no
        # module has ever had a hook. The flag answers that case with one attribute
        # read that falls through to the class.
        if _GLOBAL_FORWARD_PRE_HOOKS or _GLOBAL_FORWARD_HOOKS:
            return True
        if not self._hook_table_created:
            return False
        # NB: no bool() -- ``from jittor import *`` at the top of this module
        # rebinds the name to jittor's `bool` CAST OP, which raises on a dict.
        # The `or` chain already returns something falsy when every table is
        # missing or empty, which is all `__call__` asks.
        d = self.__dict__
        return (d.get("_forward_pre_hooks") or d.get("_forward_hooks")
                or d.get("_input_backward_hooks")
                or d.get("_output_backward_hooks")
                or d.get("_full_backward_hooks"))

    @property
    def _forward_hooks(self):
        return self._hooks("_forward_hooks", create=True)

    @_forward_hooks.setter
    def _forward_hooks(self, value):
        self.__dict__["_forward_hooks"] = value
        self.__dict__["_hook_table_created"] = True

    @property
    def _forward_pre_hooks(self):
        return self._hooks("_forward_pre_hooks", create=True)

    @_forward_pre_hooks.setter
    def _forward_pre_hooks(self, value):
        self.__dict__["_forward_pre_hooks"] = value
        self.__dict__["_hook_table_created"] = True

    @property
    def _backward_hooks(self):
        return self._hooks("_backward_hooks", create=True)

    @_backward_hooks.setter
    def _backward_hooks(self, value):
        self.__dict__["_backward_hooks"] = value
        self.__dict__["_hook_table_created"] = True

    @property
    def _backward_pre_hooks(self):
        return self._hooks("_backward_pre_hooks", create=True)

    @_backward_pre_hooks.setter
    def _backward_pre_hooks(self, value):
        self.__dict__["_backward_pre_hooks"] = value
        self.__dict__["_hook_table_created"] = True

    def _add_hook(self, name, func, prepend=False, **info):
        """Append (or prepend) one hook and return the handle that removes it."""
        hooks = self._hooks(name, create=True)
        meta = self.__dict__.get("_hook_meta")
        if meta is None:
            meta = {}
            self.__dict__["_hook_meta"] = meta
        key = next(Module._hook_serial)
        hooks[key] = func
        if info:
            meta[key] = info
        if prepend:
            hooks.move_to_end(key, last=False)

        def _remove():
            hooks.pop(key, None)
            meta.pop(key, None)

        return _RemovableHandle(_remove, key)

    def _unpack_hook(self, key, entry, meta):
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], dict):
            return entry[0], entry[1]
        return entry, meta.get(key, _EMPTY_HOOK_INFO)

    def _run_always_call_forward_hooks(self, hooks, args, kw, exc, ret=None):
        for func, info in hooks:
            try:
                if info.get("with_kwargs"):
                    res = func(self, args, kw, ret)
                else:
                    res = func(self, args, ret)
                if res is not None:
                    ret = res
            except Exception as hook_exc:
                message = (
                    f"always_call forward hook {func!r} failed during exception "
                    f"handling: {type(hook_exc).__name__}: {hook_exc}"
                )
                warnings.warn(message, RuntimeWarning, stacklevel=2)
                add_note = getattr(exc, "add_note", None)
                if callable(add_note):
                    add_note(message)

    def _current_forward_hooks(self):
        meta = self.__dict__.get("_hook_meta") or _EMPTY_HOOK_INFO
        hooks = []
        if _GLOBAL_FORWARD_HOOKS:
            for k, e in list(_GLOBAL_FORWARD_HOOKS.items()):
                func, info = self._unpack_hook(k, e, _GLOBAL_HOOK_META)
                hooks.append((("global", k), func, info))
        fhooks_table = self._hooks("_forward_hooks")
        if fhooks_table:
            for k, e in list(fhooks_table.items()):
                func, info = self._unpack_hook(k, e, meta)
                hooks.append((("local", k), func, info))
        return hooks

    def __hooked_call__(self, *args, **kw):
        from jittor.compiler import LOG
        called_always_call_hooks = set()
        full = None
        ret = None
        try:
            if _GLOBAL_FORWARD_PRE_HOOKS:
                for key, entry in list(_GLOBAL_FORWARD_PRE_HOOKS.items()):
                    func, info = self._unpack_hook(key, entry, _GLOBAL_HOOK_META)
                    if info.get("with_kwargs") or (info.get("native_kwargs") and len(kw)):
                        args_kw_result = func(self, args, kw)
                    else:
                        args_kw_result = func(self, args)
                    if args_kw_result is None:
                        continue
                    if info.get("with_kwargs"):
                        if isinstance(args_kw_result, tuple) and len(args_kw_result) == 2:
                            args, kw = args_kw_result
                        else:
                            raise RuntimeError(
                                "forward pre-hook with kwargs must return None or a tuple "
                                f"of (new_args, new_kwargs), but got {args_kw_result}."
                            )
                    else:
                        if not isinstance(args_kw_result, tuple):
                            args_kw_result = (args_kw_result,)
                        args = args_kw_result
            meta = self.__dict__.get("_hook_meta") or _EMPTY_HOOK_INFO
            pre = self._hooks("_forward_pre_hooks")
            for key, entry in list(pre.items()) if pre else ():
                func, info = self._unpack_hook(key, entry, meta)
                # torch's forward_pre_hook convention:
                #   default:          hook(module, args) -> None | new_args
                #   with_kwargs=True: hook(module, args, kwargs) -> None | (new_args, new_kwargs)
                # Torch's default pre-hook gets only (module, args), even when
                # the forward has kwargs. The native register_pre_forward_hook
                # keeps its older convention of receiving present kwargs.
                if info.get("with_kwargs") or (info.get("native_kwargs") and len(kw)):
                    args_kw_result = func(self, args, kw)
                else:
                    args_kw_result = func(self, args)
                if args_kw_result is None:
                    continue
                if info.get("with_kwargs"):
                    # with_kwargs: torch requires a (new_args, new_kwargs) pair.
                    if isinstance(args_kw_result, tuple) and len(args_kw_result) == 2:
                        args, kw = args_kw_result
                    else:
                        raise RuntimeError(
                            "forward pre-hook with kwargs must return None or a tuple "
                            f"of (new_args, new_kwargs), but got {args_kw_result}."
                        )
                else:
                    # no kwargs: torch replaces args with the return value, wrapping a
                    # single non-tuple return in a 1-tuple.
                    if not isinstance(args_kw_result, tuple):
                        args_kw_result = (args_kw_result,)
                    args = args_kw_result
            meta = self.__dict__.get("_hook_meta") or _EMPTY_HOOK_INFO
            bihooks = self._hooks("_input_backward_hooks")
            if bihooks:
                if len(kw):
                    LOG.w("backward hook not support kw")
                for key, entry in list(bihooks.items()):
                    func, _info = self._unpack_hook(key, entry, meta)
                    args = grad_hooker(args, func)
            full_hooks = self._hooks("_full_backward_hooks")
            if full_hooks:
                from .flags import flags
                if not flags.no_grad:
                    full = _ModuleBackwardHooks(
                        self,
                        tuple(self._unpack_hook(k, e, meta)[0] for k, e in full_hooks.items()),
                    )
                    args = full.wrap_inputs(args)
            # NB: do NOT wrap the forward in no_grad when `_requires_grad` is False.
            # torch's requires_grad_(False) freezes parameters, it does not stop the
            # forward from building the autograd graph; gating here severs grad for
            # re-enabled sub-params (LoRA adapters) and upstream trainables. Freezing is
            # enforced at the parameter level (see Module.requires_grad_).
            ret = self._dispatch_call(*args, **kw)
            meta = self.__dict__.get("_hook_meta") or _EMPTY_HOOK_INFO
            bohooks = self._hooks("_output_backward_hooks")
            if bohooks:
                if len(kw):
                    LOG.w("backward hook not support kw")
                for key, entry in list(bohooks.items()):
                    func, _info = self._unpack_hook(key, entry, meta)
                    if isinstance(ret, Var):
                        ret = grad_hooker((ret,), func)[0]
                    else:
                        ret = grad_hooker(ret, func)
            # Match torch's forward-hook calling convention:
            #   default:            hook(module, args, output)
            #   with_kwargs=True:   hook(module, args, kwargs, output)
            # (torch passes kwargs *before* output). Older jittor code called
            # the hook with 4 positional args whenever kwargs were present,
            # which breaks every plain 3-arg torch hook -- e.g. transformers'
            # output_hidden_states / output_attentions paths.
            for hook_id, func, info in self._current_forward_hooks():
                if info.get("always_call"):
                    called_always_call_hooks.add(hook_id)
                if info.get("with_kwargs"):
                    res = func(self, args, kw, ret)
                else:
                    res = func(self, args, ret)
                if res is not None:
                    ret = res
        except BaseException as exc:
            # torch's always_call=True: the hook runs even when a pre-hook,
            # forward, or another forward hook raised. It gets None for the
            # output there -- there is none. Track executed hook IDs so an
            # always_call hook never runs twice on the same invocation.
            always = [
                (func, info)
                for hook_id, func, info in self._current_forward_hooks()
                if info.get("always_call") and hook_id not in called_always_call_hooks
            ]
            if always:
                self._run_always_call_forward_hooks(always, args, kw, exc, ret)
            raise
        return full.wrap_outputs(ret) if full is not None else ret

    def register_forward_hook(self, func, *, prepend=False, with_kwargs=False, always_call=False):
        ''' Register a forward function hook that will be called after Module.execute.

        Follows torch's calling convention. By default the hook is called as::

            hook(module, input_args, output)

        If ``with_kwargs=True`` it is called as (torch passes kwargs before
        output)::

            hook(module, input_args, input_kwargs, output)

        If the hook returns a value it replaces the module output -- and the
        next hook sees the replacement. Any number of hooks may be registered;
        they run in registration order, or first if ``prepend=True``. With
        ``always_call=True`` the hook also runs when the forward raises (with
        ``None`` for the output). Returns a handle whose ``.remove()`` detaches
        this hook and only this hook.
        '''
        # NB: don't call bool() here -- the torch-compat layer rebinds the name
        # ``bool`` in this module's globals to a dtype object; use truthiness.
        return self._add_hook(
            "_forward_hooks", func, prepend=prepend,
            with_kwargs=True if with_kwargs else False,
            always_call=True if always_call else False)

    def remove_forward_hook(self):
        ''' Removes EVERY forward hook on this module.

        jittor's documented spelling, kept as-is. To drop one hook, use the
        handle its ``register_forward_hook`` returned.
        '''
        self.__dict__.pop("_forward_hooks", None)

    def register_pre_forward_hook(self, func):
        ''' Register a forward function hook that will be called before Module.execute.

        The hook function will be called with the following arguments::

            hook(module, input_args)
        or::
            hook(module, input_args, input_kwargs)

        Returns a removable handle, like ``register_forward_pre_hook``.
        '''
        return self._add_hook("_forward_pre_hooks", func, native_kwargs=True)

    def register_forward_pre_hook(self, func, *, prepend=False, with_kwargs=False):
        ''' torch-compatible alias of the pre-forward hook.

        transformers / peft / ms-swift call ``register_forward_pre_hook`` (torch's
        spelling) -- notably ms-swift's multimodal template registers one with
        ``with_kwargs=True`` to swap ``input_ids`` for ``inputs_embeds`` before the
        forward. Mirrors torch's signature and returns a ``.remove()``-able handle.
        With ``with_kwargs=True`` the hook is called as ``hook(module, args, kwargs)``
        and may return ``(new_args, new_kwargs)``; otherwise ``hook(module, args)``
        returning ``None`` or replacement args. Several may be registered; each
        sees the arguments the one before it returned.
        '''
        return self._add_hook("_forward_pre_hooks", func, prepend=prepend,
                              with_kwargs=True if with_kwargs else False)

    def remove_pre_forward_hook(self):
        ''' Removes EVERY pre-forward hook on this module. '''
        self.__dict__.pop("_forward_pre_hooks", None)

    def register_input_backward_hook(self, func):
        ''' Hook the gradients flowing into this module. Returns a handle. '''
        return self._add_hook("_input_backward_hooks", func)

    def remove_input_backward_hook(self):
        self.__dict__.pop("_input_backward_hooks", None)

    def register_output_backward_hook(self, func):
        ''' Hook the gradients flowing out of this module. Returns a handle. '''
        return self._add_hook("_output_backward_hooks", func)

    def remove_output_backward_hook(self):
        self.__dict__.pop("_output_backward_hooks", None)

    def register_backward_hook(self, func):
        ''' hook both input and output on backpropergation of this module.

Arguments of hook are defined as::

    hook(module, grad_input:tuple(jt.Var), grad_output:tuple(jt.Var)) -> tuple(jt.Var) or None

`grad_input` is the origin gradients of input of this module, `grad_input` is the  gradients of output of this module, return value is used to replace the gradient of input.

Returns a handle that removes both halves.
        '''
        _grad_output = None
        def bohook(grad_output):
            nonlocal _grad_output
            _grad_output = grad_output
        def bihook(grad_input):
            return func(self, grad_input, _grad_output)
        bi = self.register_input_backward_hook(bihook)
        bo = self.register_output_backward_hook(bohook)
        def _remove_both():
            bi.remove()
            bo.remove()
        return _RemovableHandle(_remove_both, bi.id)

    def remove_backward_hook(self):
        ''' Removes the backward input and output hooks.
        '''
        self.remove_input_backward_hook()
        self.remove_output_backward_hook()

    def _place_hooker(self):
        """No longer needed; kept so out-of-tree callers do not break.

        This used to swap ``__call__`` and ``__hooked_call__`` on the class,
        which is what made hook installation class-wide and irreversible.
        ``__call__`` consults the instance's hook tables itself now, so there
        is nothing to place.
        """

    def children(self) -> List:
        ''' Returns an List of the children modules. '''
        # Standard dfs computes each child's own children before invoking
        # the callback, even though it immediately prunes that subtree.
        children = _WALK_CHILDREN.get(type(self).dfs)
        if children is not None and "dfs" not in self.__dict__:
            pairs = children(self)
            if not pairs:
                return []
            if all(type(child).dfs in _WALK_CHILDREN and "dfs" not in child.__dict__
                   for _, child in pairs):
                return _uniq(child for _, child in pairs)
        cd = []
        seen = set()
        def callback(parents, k, v, n):
            if len(parents) == 1 and isinstance(v, Module):
                if id(v) not in seen:
                    cd.append(v)
                    seen.add(id(v))
                return False
        self.dfs([], None, callback, None)
        return cd

    def extra_repr(self):
        # Reentrancy guard: extra_repr introspects __init__ args and str()'s their
        # values. When a value is itself a sub-module (e.g. peft wraps a
        # `base_layer`, or passes ModuleDicts), str()'ing it re-enters the full
        # __str__/dfs traversal -- which calls extra_repr again -- re-walking the
        # subtree at every node => exponential blowup / RecursionError on deep
        # wrapped models. torch's extra_repr never recurses into sub-modules; mirror
        # that by short-circuiting any nested extra_repr triggered mid-render.
        if getattr(Module, "_in_extra_repr", False):
            return ""
        Module._in_extra_repr = True
        try:
            ss = []
            n = len(self.__init__.__code__.co_varnames)
            if self.__init__.__defaults__ is not None:
                n -= len(self.__init__.__defaults__)
            for i, k in enumerate(self.__init__.__code__.co_varnames[1:]):
                v = getattr(self, k) if hasattr(self, k) else None
                if isinstance(v, Var): v = v.peek()
                s = f"{k}={v}" if i >= n else str(v)
                ss.append(s)
        finally:
            Module._in_extra_repr = False
        return ", ".join(ss)

    def apply(self, func):
        ''' Applies a function to all sub-modules recursively (children first) and returns self. '''
        ms = []
        def callback_leave(parents, k, v, n):
            if isinstance(v, Module):
                ms.append(v)
        self.dfs([], None, lambda parents, k, v, n: None, callback_leave)
        for m in _uniq(ms):
            func(m)
        return self

    def load_parameters(self, params):
        ''' loads parameters to the Module.

        :param params: dictionary of parameter names and parameters.
        '''
        import jittor as jt
        from jittor.compiler import LOG
        from .var import array
        n_failed = 0
        mismatched = []
        for key in params.keys():
            v = self
            key_ = key.split('.')
            end = 0
            for index, k in enumerate(key_):
                if isinstance(v, jt.nn.ParameterList):
                    # ParameterList and its ParameterDict alias store Vars in
                    # slots. A dictionary key can contain dots or shadow a method.
                    try:
                        v = v._get_var_slot(".".join(key_[index:]))
                    except KeyError:
                        pass  # The path may instead descend into a child module.
                    else:
                        break
                if isinstance(v, jt.nn.Sequential):
                    if (k in v.layers):
                        v = v[k]
                    elif k.isdigit() and (ori_int(k) in v.layers):
                        v = v[ori_int(k)]
                    elif hasattr(v, k):
                        v = getattr(v, k)
                        if v is None:
                            continue
                        assert isinstance(v, (Module, Var)), \
                            f"expect a jittor Module or Var, but got <{v.__class__.__name__}>, key: {key}"
                    else:
                        end=1
                        break
                else:
                    if hasattr(v, k):
                        v = getattr(v, k)
                        if v is None:
                            continue
                        assert isinstance(v, (Module, Var)), \
                            f"expect a jittor Module or Var, but got <{v.__class__.__name__}>, key: {key}"
                    else:
                        end = 1
                        break
            if end == 1:
                if not key.endswith("num_batches_tracked"):
                    n_failed += 1
                    LOG.w(f'load parameter {key} failed ...')
            else:
                assert isinstance(v, Var), \
                    f"expect a jittor Var, but got <{v.__class__.__name__}>, key: {key}"
                if isinstance(params[key], np.ndarray) or isinstance(params[key], list):
                    param = array(params[key])
                elif isinstance(params[key], Var):
                    param = params[key]
                else:
                    # assume is pytorch tensor
                    param = array(params[key].cpu().detach().numpy())
                if (key.endswith("num_batches_tracked") and param.ndim == 0
                        and tuple(v.shape) == (1,)):
                    # Native BatchNorm keeps its non-persistent legacy counter
                    # as one element; Torch checkpoints store a scalar.
                    param = param.reshape(v.shape)
                if param.shape == v.shape:
                    LOG.v(f'load parameter {key} success ...')
                    v.update(param)
                    v.sync(False, False)
                else:
                    mismatched.append(
                        f"size mismatch for {key}: copying a param with shape "
                        f"{list(param.shape)} from checkpoint, the shape in "
                        f"current model is {list(v.shape)}.")
        # A value of the wrong shape cannot be loaded at all; carrying on would
        # leave that parameter at its initialisation without anyone noticing.
        if mismatched:
            raise RuntimeError(
                f"Error(s) in loading state_dict for {type(self).__name__}:\n\t"
                + "\n\t".join(mismatched))
        if n_failed:
            LOG.w(f"load total {len(params)} params, {n_failed} failed")

    def save(self, path: str):
        ''' saves parameters to a file.

        :param path: path to save.
        :type path: str

        Example::

            >>> class Net(nn.Module):
            >>> ...
            >>> net = Net()
            >>> net.save('net.pkl')
            >>> net.load('net.pkl')
        '''
        from jittor.serialization.native import safepickle
        params = self.state_dict()
        # Convert Vars to numpy before pickling. Pickling jittor Vars directly recurses
        # under the torch-compat layer (the Parameter/.grad bridge creates a reference
        # cycle), so model.save() RecursionError'd on torch-as-jittor. numpy values are
        # portable and load_state_dict/load() restore them; a fresh dict, model untouched.
        params = {k: (v.numpy() if isinstance(v, Var) else v) for k, v in params.items()}
        safepickle(params, path)

    def load(self, path: str):
        ''' loads parameters from a file.

        :param path: path to load.
        :type path: str

        Example::

            >>> class Net(nn.Module):
            >>> ...
            >>> net = Net()
            >>> net.save('net.pkl')
            >>> net.load('net.pkl')

        This method also supports loading a state dict from a pytorch .pth file.

        .. note::
            若载入参数出现模型定义中没有的参数名, jittor 会输出如下警告, 并忽略此参数:

            >>> [w 0205 21:49:39.962762 96 __init__.py:723] load parameter w failed ...
            >>> [w 0205 21:49:39.962906 96 __init__.py:741] load total 100 params, 1 failed

            若载入参数的 shape 与模型定义不一致, 则抛出 RuntimeError, 列出所有不一致的参数:

            >>> RuntimeError: Error(s) in loading state_dict for Net:
            >>>     size mismatch for w: copying a param with shape [3, 100, 100] from checkpoint, the shape in current model is [1000, 100].
        '''
        from jittor.serialization.native import load
        self.load_parameters(load(path))

    def _set_training(self, is_train):
        """Flip ``is_train`` on this module and every sub-module.

        That is ALL train()/eval() do, as in torch: the flag decides what
        BatchNorm and Dropout do, and nothing else. Freezing is a separate
        thing, spelled ``requires_grad``.

        ``eval()`` used to also call ``stop_grad()`` on every parameter and
        remember, in a dict keyed by ``id(p)``, which ones ``train()`` should
        later ``start_grad()``. Three things were wrong with that, all silent:

        * **torch's eval() does not freeze anything.** Evaluating a loss with
          gradients (adversarial examples, Grad-CAM, meta-learning inner loops,
          any "eval then backprop" script ported from torch) got no gradient at
          all after ``model.eval()``, with nothing said. And ``stop_grad()`` is
          documented in ``var_holder.h`` as *permanent* -- ``start_grad()``
          does not undo it, it detaches and swaps in a NEW Var node.

        * **``id(p)`` is not an identity.** CPython reuses the id of a
          collected object, so after a Var was replaced (a dtype cast, a
          checkpoint load -- ``from_pretrained`` does both) or garbage
          collected, ``train()`` looked up an unrelated Var's entry and
          restored the wrong answer. The dict also only ever grew.

        * **The backup lives on whichever module you called eval() on.**
          ``child.eval()`` then ``parent.train()`` found no backup on the
          parent, so the child's parameters stayed frozen for the rest of the
          process -- the model trained, that sub-tree did not, and the loss
          curve was the only hint.

        Deliberate freezing was destroyed too: ``requires_grad = False`` is a
        different, reversible flag, but ``eval()``'s ``stop_grad()`` clears it
        and records "was trainable", so an eval/train round trip silently
        UNFROZE a parameter the caller had frozen on purpose.

        For the memory that the old ``eval()`` incidentally saved, use what
        torch users use: ``with jt.no_grad():`` around inference.
        """
        def callback(parents, k, v, n):
            if isinstance(v, Module):
                v._set_training_mode(is_train)
        self.dfs([], None, callback, None)
        return self

    def _set_training_mode(self, mode):
        d = self.__dict__
        changed = d.get("is_train", True) != mode
        if changed:
            if "_auto_graph_replay" in d:
                from jittor._runtime.graph_replay import reset_auto_replay
                reset_auto_replay(self)
            _bump_train_epoch()
            self.is_train = mode
        elif "is_train" not in d:
            self.is_train = mode

    def eval(self):
        ''' Sets the module in evaluation mode.

        Only the training flag changes -- BatchNorm switches to its running
        statistics and Dropout becomes a no-op. Parameters are NOT frozen; use
        ``requires_grad_(False)`` to freeze, or ``with jt.no_grad():`` to skip
        building the graph. See ``_set_training``. '''
        return self._set_training(False)

    def train(self):
        ''' Sets the module in training mode.

        The mirror of ``eval()``: only the training flag changes. It does not
        unfreeze anything, so a parameter frozen with ``requires_grad_(False)``
        stays frozen. See ``_set_training``. '''
        return self._set_training(True)

    def is_training(self) -> bool:
        ''' Returns whether the module is in training mode.'''
        if not hasattr(self, "is_train"):
            self.is_train = True
        return self.is_train

    @property
    def training(self):
        if not hasattr(self, "is_train"):
            self.is_train = True
        return self.is_train

    @training.setter
    def training(self, value):
        self._set_training_mode(value)

    @training.deleter
    def training(self):
        if "is_train" in self.__dict__:
            self.__dict__.pop("is_train", None)
            _bump_train_epoch()

    def mpi_param_broadcast(self, root=0):
        # Read through to the owner, never a module-level snapshot. 6.B15.
        from jittor import compile_extern
        if not compile_extern.in_mpi: return
        for p in self.parameters():
            p.update(p.mpi_broadcast(root))

    def __setattr__(self, key, value):
        attributes = self.__dict__
        old = attributes.get(key)
        old_is_mod = isinstance(old, Module)
        new_is_mod = isinstance(value, Module)
        if old_is_mod or new_is_mod:
            attributes.pop("_jt_child_pairs", None)
            _bump_train_epoch()
        elif key == "is_train" and old != value:
            _bump_train_epoch()
        if value is None and old_is_mod:
            attributes.setdefault("_module_none_names", set()).add(key)
        elif value is not None:
            none_names = attributes.get("_module_none_names")
            if none_names:
                none_names.discard(key)
        new_is_var = isinstance(value, Var)
        if new_is_var or isinstance(old, Var) or key in (
            "_buffer_names", "_parameter_names", "_non_parameter_names",
            "_non_persistent_buffer_names", "_torch_parameter_mapping_override",
        ):
            attributes.pop("_jt_var_names", None)
            _bump_var_epoch()
        if new_is_var and not key.startswith("_"):
            buffers = attributes.get("_buffer_names", ())
            parameters = attributes.setdefault("_parameter_names", set())
            non_parameters = attributes.setdefault("_non_parameter_names", set())
            if key not in buffers:
                buffer_alias = any(attributes.get(name) is value for name in buffers)
                value_attrs = value.__dict__
                if ((buffer_alias and key not in parameters)
                        or value_attrs.get("is_buffer") is True
                        or value_attrs.get("persistent") is False):
                    parameters.discard(key)
                    non_parameters.add(key)
                else:
                    parameters.add(key)
                    non_parameters.discard(key)
        object.__setattr__(self, key, value)

    def __delattr__(self, key):
        attributes = self.__dict__
        old = attributes.get(key)
        if isinstance(old, Module):
            attributes.pop("_jt_child_pairs", None)
            _bump_train_epoch()
        elif key == "is_train":
            _bump_train_epoch()
        if isinstance(old, Var) or key in (
            "_buffer_names", "_parameter_names", "_non_parameter_names",
            "_non_persistent_buffer_names", "_torch_parameter_mapping_override",
        ):
            attributes.pop("_jt_var_names", None)
            _bump_var_epoch()
        object.__delattr__(self, key)
        # Deletion ends the buffer registration, even for a None placeholder.
        attributes.get("_buffer_names", set()).discard(key)
        attributes.get("_non_persistent_buffer_names", set()).discard(key)

    def __getattr__(self, key):
        return object.__getattribute__(self, key)

    def register_buffer(self, key, value=None, persistent=True, **kwargs):
        # Torch spells the payload keyword ``tensor``; accept it alongside
        # Jittor's historical positional ``value`` without swallowing other
        # misspelled arguments.
        if value is None and "tensor" in kwargs:
            value = kwargs.pop("tensor")
        if kwargs:
            unexpected = next(iter(kwargs))
            raise TypeError("register_buffer() got an unexpected keyword argument '%s'" % unexpected)
        # torch allows registering a None buffer as a placeholder (e.g. vLLM's
        # FusedMoE expert_map when there is no expert parallelism). Don't try to
        # tag attributes on None.
        # Track buffer attribute NAMES on the module (like torch's _buffers dict).
        # The per-Var is_buffer/persistent tags are lost when from_pretrained's
        # dtype cast / weight-load REPLACES the buffer Var with a fresh one, so
        # parameters()/named_parameters() can no longer tell it's a buffer and it
        # leaks into the optimizer (then weight-decay corrupts e.g. rope inv_freq).
        # Name-based tracking survives any Var replacement -- the torch invariant.
        self.__dict__.setdefault("_buffer_names", set()).add(key)
        non_persistent = self.__dict__.setdefault(
            "_non_persistent_buffer_names", set()
        )
        if persistent:
            non_persistent.discard(key)
        else:
            non_persistent.add(key)
        self.__dict__.setdefault("_parameter_names", set()).discard(key)
        self.__dict__.setdefault("_non_parameter_names", set()).discard(key)
        self.__dict__.pop("_jt_var_names", None)
        _bump_var_epoch()
        object.__setattr__(self, key, value)
        return value

    @property
    def _buffers(self):
        # This module's own buffers, persistent and not, keyed by attribute name --
        # torch's ``_buffers``. Stored as a live weakref view in ``__dict__``.
        attributes = vars(self)
        view = attributes.get("_buffers")
        if not isinstance(view, _ModuleVars) or view._owner() is not self:
            view = attributes["_buffers"] = _ModuleVars(self, "buffers")
        return view

    def named_buffers(self, recurse=True):
        ''' Returns a list of (name, buffer) for all registered buffers.

        Like torch, recurse=True (default) descends into all child modules,
        prefixing names with the submodule path, and returns every registered
        buffer regardless of persistence. A buffer reachable under more than one
        name is returned once, under the first.
        '''
        return self._named_vars("buffers", recurse)

    def named_children(self,):
        return list(_module_children(self))

    def _convert_float_vars(self, method):
        '''Convert every floating-point parameter and buffer in this module.'''
        seen = set()
        values = self._named_vars("parameters") + self._named_vars("buffers")
        for _, value in values:
            if id(value) in seen:
                continue
            seen.add(id(value))
            if value.dtype.is_float():
                value.assign(getattr(value, method)())
        return self

    def float64(self):
        '''convert all floating-point parameters and buffers to float64'''
        self._amp_level = 0
        return self._convert_float_vars("float64")

    def float32(self):
        '''convert all floating-point parameters and buffers to float32'''
        self._amp_level = 0
        return self._convert_float_vars("float32")

    def float16(self):
        '''convert all floating-point parameters and buffers to float16'''
        return self._convert_float_vars("float16")

    def bfloat16(self):
        '''convert all floating-point parameters and buffers to bfloat16'''
        return self._convert_float_vars("bfloat16")

    def half(self):
        '''convert all floating-point parameters and buffers to float16'''
        return self.float16()

    def float_auto(self):
        '''convert all parameters to float16 or float32 automatically
        by jt.flags.auto_mixed_precision_level and jt.flags.amp_reg'''
        self._amp_level = -1
        for p in self.parameters():
            if p.dtype.is_float():
                p.assign(p.float_auto())
        return self


def _module_children(module):
    """The ``(key, submodule)`` pairs `Module.dfs` descends into."""
    d = module.__dict__
    cached = d.get("_jt_child_pairs")
    if cached is not None:
        return cached
    pairs = _attr_pairs(d, Module)
    if pairs is None:
        pairs = [(key, value) for key, value in d.items() if isinstance(value, Module)]
    pairs = tuple(pairs)
    d["_jt_child_pairs"] = pairs
    return pairs


_WALK_CHILDREN[Module.dfs] = _module_children


def make_module(func, exec_n_args=1):
    class MakeModule(Module):
        def __init__(self, *args, **kw):
            self.args = args
            self.kw = kw
        def execute(self, *args):
            return func(*args, *self.args, **self.kw)
        def __str__(self):
            return f"{func.__name__}({self.extra_repr()})"
        def extra_repr(self):
            return ",".join(map(str, self.args))
    MakeModule.__name__ = func.__name__
    return MakeModule
