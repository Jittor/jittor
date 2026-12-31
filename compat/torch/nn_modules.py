"""Torch ``nn.modules`` namespace and global module registration hooks."""

import types
import weakref
from typing import Any, cast
from collections import namedtuple

import jittor as jt

from .context import registry_for, get_install_context
from .api_delegates import bind_delegates
from .fidelity import Fidelity, register_fidelity
from . import nn_frontend as _nn_frontend
from ..transaction import set_attr
from ..diagnostics import EXPECTED, swallowed
import jittor._core.module as _core_module
from jittor._core.module import (
    _GLOBAL_FORWARD_HOOKS,
    _GLOBAL_FORWARD_PRE_HOOKS,
    _GLOBAL_HOOK_LISTENERS,
    register_module_forward_hook,
    register_module_forward_pre_hook,
)


def _on_global_hook_state_change(active):
    _nn_frontend.set_global_hooks_active(active)


if _on_global_hook_state_change not in _GLOBAL_HOOK_LISTENERS:
    _GLOBAL_HOOK_LISTENERS.append(_on_global_hook_state_change)


def _sync_registration_hook_slot(hooks):
    _core_module._MODULE_REGISTRATION_HOOK = (
        _notify_module_registration if hooks else None
    )


def _notify_module_registration(self, name, value):
    reference = getattr(type(self), "_torch_registration_context", None)
    context = reference() if reference is not None else None
    if context is None:
        return value
    state = context.state.get("nn_module_registration")
    if state is None:
        return value
    for hook in tuple(state["hooks"].values()):
        replacement = hook(self, name, value)
        if replacement is not None:
            value = replacement
    return value


class _ModuleRegistrationHandle:
    def __init__(self, hooks, hook_id, on_change=None):
        self.hooks, self.id = hooks, hook_id
        self._hook = hooks[hook_id]
        self._on_change = on_change

    def remove(self):
        if self.hooks.get(self.id) is self._hook:
            self.hooks.pop(self.id, None)
            if self._on_change is not None:
                self._on_change(self.hooks)
        self._hook = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


class _IncompatibleKeys(namedtuple("IncompatibleKeys", "missing_keys unexpected_keys")):
    __slots__ = ()


def register_module_module_registration_hook(hook):
    if not callable(hook):
        raise TypeError("module registration hook must be callable")
    state = get_install_context(jt).state["nn_module_registration"]
    hooks = state["hooks"]
    hook_id = max(hooks, default=-1) + 1
    hooks[hook_id] = hook
    _sync_registration_hook_slot(hooks)
    return _ModuleRegistrationHandle(hooks, hook_id, _sync_registration_hook_slot)


def module_setattr(self, name, value):
    reference = getattr(type(self), "_torch_registration_context", None)
    context = reference() if reference is not None else None
    if context is None:
        raise RuntimeError("Module registration owner is no longer active")
    state = context.state["nn_module_registration"]
    hooks = state["hooks"]
    if hooks:
        mod_type = state["module_type"]
        should_fire = isinstance(value, mod_type)
        if not should_fire and value is None and isinstance(name, str):
            attrs = self.__dict__
            layers = attrs.get("layers")
            should_fire = (
                isinstance(attrs.get(name), mod_type)
                or name in attrs.get("_module_none_names", ())
                or (isinstance(layers, dict) and name in layers)
            )
        if should_fire:
            for hook in tuple(hooks.values()):
                replacement = hook(self, name, value)
                if replacement is not None:
                    value = replacement
    return state["setattr"](self, name, value)


setattr(cast(Any, module_setattr), "_torch_module_registration_hooks", True)


def install_module_namespace(nn, registry=None):
    modules = registry_for(jt, registry).module_map
    modules_pkg = getattr(nn, "modules", None)
    if modules_pkg is None:
        try:
            from jittor.nn import modules as imported_modules_pkg
        except EXPECTED as exc:
            swallowed("torch/nn_modules.py install_module_namespace: from jittor.nn import modules as modules_pkg", exc)
            modules_pkg = imported_modules_pkg
    if modules_pkg is None:
        modules_pkg = types.ModuleType("torch.nn.modules")
    modules["torch.nn.modules"] = modules_pkg
    modules_pkg = cast(Any, modules_pkg)
    modules_pkg.__path__ = getattr(modules_pkg, "__path__", [])

    module_mod = modules.get("torch.nn.modules.module")
    if module_mod is None:
        module_mod = types.ModuleType("torch.nn.modules.module")
        modules["torch.nn.modules.module"] = module_mod
    module_mod.Module = nn.Module
    module_mod._EXTRA_STATE_KEY_SUFFIX = "_extra_state"
    module_mod._global_backward_hooks = getattr(module_mod, "_global_backward_hooks", {})
    module_mod._global_forward_hooks = _GLOBAL_FORWARD_HOOKS
    module_mod._global_forward_pre_hooks = _GLOBAL_FORWARD_PRE_HOOKS
    module_mod.register_module_forward_hook = register_module_forward_hook
    module_mod.register_module_forward_pre_hook = register_module_forward_pre_hook

    registration_hooks = getattr(nn.Module, "_torch_global_module_registration_hooks", None)
    if registration_hooks is None:
        registration_hooks = {}
        nn.Module._torch_global_module_registration_hooks = registration_hooks

    context = get_install_context(registry_for(jt, registry).target_namespace)
    state = context.state.get("nn_module_registration")
    if state is None or state["module_type"] is not nn.Module:
        original = nn.Module.__setattr__
        if original is module_setattr:
            raise RuntimeError("Module registration hooks already belong to another context")
        bind_delegates(context, "nn_module_registration", {
            "module_type": nn.Module, "hooks": registration_hooks, "setattr": original,
        })
    set_attr(nn.Module, "_torch_registration_context", weakref.ref(context), context=context)
    set_attr(nn.Module, "__setattr__", module_setattr, context=context)
    _sync_registration_hook_slot(registration_hooks)

    module_mod._global_module_registration_hooks = registration_hooks
    module_mod.register_module_module_registration_hook = register_module_module_registration_hook
    module_mod._IncompatibleKeys = getattr(module_mod, "_IncompatibleKeys", _IncompatibleKeys)
    register_fidelity("torch.nn.modules.module.register_module_module_registration_hook",
                      register_module_module_registration_hook, Fidelity.APPROXIMATE,
                      "Ordered module replacement hooks; ownership follows the active frontend context")
    register_fidelity("torch.nn.modules.module.register_module_forward_hook",
                      register_module_forward_hook, Fidelity.APPROXIMATE,
                      "Global forward hooks invoked on every Module call with prepend, with_kwargs, and always_call")
    register_fidelity("torch.nn.modules.module.register_module_forward_pre_hook",
                      register_module_forward_pre_hook, Fidelity.APPROXIMATE,
                      "Global forward pre-hooks invoked before every Module call with prepend and with_kwargs")
    setattr(modules_pkg, "Module", nn.Module)
    setattr(modules_pkg, "module", module_mod)
    for class_name in dir(nn):
        if class_name and class_name[0].isupper() and not hasattr(modules_pkg, class_name):
            try:
                setattr(modules_pkg, class_name, getattr(nn, class_name))
            except (AttributeError, TypeError) as exc:
                swallowed("torch/nn_modules.py install_module_namespace: setattr(modules_pkg, class_name, getattr(nn, class_name))", exc)

    container_mod = modules.get("torch.nn.modules.container")
    if container_mod is None:
        container_mod = types.ModuleType("torch.nn.modules.container")
        modules["torch.nn.modules.container"] = container_mod
    for class_name in ("Sequential", "ModuleList", "ModuleDict", "ParameterList", "ParameterDict"):
        if hasattr(nn, class_name):
            setattr(container_mod, class_name, getattr(nn, class_name))
    setattr(modules_pkg, "container", container_mod)
    return modules_pkg
