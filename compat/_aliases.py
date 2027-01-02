"""Torch compatibility aliases and namespace publication policy."""

from __future__ import absolute_import

import os
import sys

from .._runtime import import_aliases as _native

COMPAT_ALIASES = {
    "jittor.compat.contrib": "jittor.contrib",
    "jittor.torch_compat": "jittor.compat.torch",
    "jittor.torch_compat.context": "jittor.compat.torch.context",
    "jittor.torch_compat.functional": "jittor.compat.torch.functional",
    "jittor.torch_compat.grad": "jittor.compat.torch.grad",
    "jittor.torch_compat.lr_scheduler": "jittor.compat.torch.lr_scheduler",
    "jittor.torch_compat.nested": "jittor.compat.torch.nested",
    "jittor.torch_compat.optimizers": "jittor.compat.torch.optimizers",
    "jittor.torch_compat.serialization": "jittor.compat.torch.serialization",
    "jittor.torch_compat.types": "jittor.compat.torch.types",
    "jittor.torch_compat.publication": "jittor.compat.torch.publication",
    "jittor.torch_compat.distribution": "jittor.compat.torch.distribution",
    "jittor.torch_fsdp2_compat": "jittor.compat.fsdp2",
    "jittor.torch_fsdp2_compat.api": "jittor.compat.fsdp2.api",
    "jittor.torch_fsdp2_compat.common": "jittor.compat.fsdp2.common",
    "jittor.torch_fsdp2_compat.compat_types": "jittor.compat.fsdp2.compat_types",
    "jittor.torch_fsdp2_compat.config": "jittor.compat.fsdp2.config",
    "jittor.torch_fsdp2_compat.dtensor": "jittor.compat.fsdp2.dtensor",
    "jittor.torch_fsdp2_compat.grad_sync": "jittor.compat.fsdp2.grad_sync",
    "jittor.torch_fsdp2_compat.installer": "jittor.compat.fsdp2.installer",
    "jittor.torch_fsdp2_compat.optimizer": "jittor.compat.fsdp2.optimizer",
    "jittor.torch_fsdp2_compat.shard": "jittor.compat.fsdp2.shard",
    "jittor.torch_shim": "jittor.compat.shim",
    "jittor.torch_shim.bootstrap": "jittor.compat.shim.bootstrap",
    "jittor.torch_shim.publication": "jittor.compat.torch.publication",
    "jittor.torch_shim.distribution": "jittor.compat.torch.distribution",
    "jittor.torch_shim.deploy": "jittor.compat.shim.deploy",
    "jittor.torch_shim.cpp_extension": "jittor.compat.shim.cpp_extension",
    "jittor.torch_shim.cpp_extension.torch_utils": "jittor.compat.shim.cpp_extension.torch_utils",
    "jittor.torch_shim.torch_utils": "jittor.compat.shim.cpp_extension.torch_utils",
    "jittor.torch_shim.flashattn_jittor": "jittor.compat.shim.backends.flash_attention",
    "jittor.torch_shim.flashattn": "jittor.compat.shim.backends.flash_attention",
    "jittor.torch_shim.flash_attention": "jittor.compat.shim.backends.flash_attention",
    "jittor.torch_shim.readonly_extensions": "jittor.compat.shim.extensions.readonly",
    "jittor.torch_shim.readonly": "jittor.compat.shim.extensions.readonly",
    "jittor.compat.shim.torch_utils": "jittor.compat.shim.cpp_extension.torch_utils",
    "jittor.compat.shim.flashattn_jittor": "jittor.compat.shim.backends.flash_attention",
    "jittor.compat.shim.flashattn": "jittor.compat.shim.backends.flash_attention",
    "jittor.compat.shim.readonly_extensions": "jittor.compat.shim.extensions.readonly",
    "jittor.compat.shim.readonly": "jittor.compat.shim.extensions.readonly",
    "jittor.triton_shim": "jittor.compat.triton",
    "jittor.triton_shim.backend": "jittor.compat.triton.backend",
    "jittor.triton_shim.deploy": "jittor.compat.triton.deploy",
    "jittor.triton_shim.language": "jittor.compat.triton.language",
    "jittor.triton_shim.launch": "jittor.compat.triton.launch",
}
_TORCH_PARENT_BINDING_EXCEPTIONS = frozenset(("torch.distributed._composable.fsdp.fully_shard",))


def _activate_torch_alias(module):
    """Historical module spelling requests the same independent frontend."""
    root = sys.modules.get("jittor")
    if root is not None:
        from .shim.runtime import activate
        activate(_root_module=root, _composition=True, verbose=False)


_native.register_aliases(
    COMPAT_ALIASES,
    packages=["jittor.compat.torch","jittor.compat.fsdp2","jittor.compat.shim","jittor.compat.shim.cpp_extension","jittor.compat.triton"],
    lazy_parent_bindings=(
        alias for alias in COMPAT_ALIASES
        if alias == "jittor.torch_compat" or alias.startswith("jittor.torch_fsdp2_compat.")
    ),
    on_import={"jittor.torch_compat": _activate_torch_alias},
)
ALIASES = _native.ALIASES
import_alias = _native.import_alias
_publish_alias = _native._publish_alias

def _is_deployed_torch_placeholder(module):
    source = getattr(module, "__file__", None)
    if not source:
        return False
    path = os.path.realpath(os.fspath(source))
    return bool(
        getattr(module, "_jittor_torch_shim_placeholder", False)
        and getattr(module, "__name__", "") == "torch"
        and os.path.basename(path) == "__init__.py"
        and os.path.basename(os.path.dirname(path)) == "torch"
    )


def _torch_namespace():
    return {
        name: module
        for name, module in sys.modules.items()
        if name == "torch" or name.startswith("torch.")
    }


def torch_namespace_owned(root_module):
    """Return whether the complete Torch graph is still owned by ``root_module``."""

    namespace = {name: module for name, module in _torch_namespace().items()}
    torch_root = namespace.get("torch")
    if torch_root is None or root_module is None:
        return False
    if torch_root is not root_module:
        from .torch.publication import namespace_owner
        if namespace_owner(torch_root) is not root_module:
            return False
    context = (vars(torch_root).get("_torch_compat_install_context")
               or vars(root_module).get("_torch_compat_install_context"))
    registry = getattr(context, "registry", None)
    published = getattr(registry, "_published", None)
    if not published:
        return False
    owned = {
        name: module
        for name, module in published.items()
        if name == "torch" or name.startswith("torch.")
    }
    if not (
        namespace.keys() == owned.keys()
        and all(namespace[name] is module for name, module in owned.items())
    ):
        return False
    for name, module in owned.items():
        if "." not in name or name in _TORCH_PARENT_BINDING_EXCEPTIONS:
            continue
        parent_name, attr = name.rsplit(".", 1)
        parent = owned.get(parent_name)
        if name.startswith("torch._higher_order_ops.") and attr in ("associative_scan", "out_dtype"):
            parent_value = getattr(parent, attr, None) if parent is not None else None
            module_value = getattr(module, attr, None)
            if parent is None or (parent_value is not module and parent_value is not module_value):
                return False
            continue
        if name == "torch.multiprocessing.spawn":
            # The parent intentionally exports the child module's function.
            # Check both against its owner so replacing both cannot pass.
            installer = sys.modules.get("jittor.compat.torch.installers.multiprocessing")
            spawn = vars(installer).get("spawn") if installer is not None else None
            if (parent is None or not callable(spawn)
                    or vars(parent).get("spawn") is not spawn
                    or vars(module).get("spawn") is not spawn):
                return False
            continue
        if parent is not None and getattr(parent, attr, None) is not module:
            return False
    return True


def torch_namespace_claimable(root_module):
    namespace = _torch_namespace()
    current = namespace.get("torch")
    children = tuple(name for name in namespace if name.startswith("torch."))
    if current is None:
        return not children
    from .torch.publication import namespace_owner
    if current is root_module or namespace_owner(current) is root_module:
        context = (vars(current).get("_torch_compat_install_context")
                   or vars(root_module).get("_torch_compat_install_context"))
        registry = getattr(context, "registry", None)
        if getattr(registry, "_published", None):
            return torch_namespace_owned(root_module)
        return not children
    return _is_deployed_torch_placeholder(current) and not children


def torch_compat_requested(root_module, preflight=None):
    """Return whether this process explicitly selected the Torch API mode."""

    if bool(getattr(preflight, "active", False)):
        return True
    current = _torch_namespace().get("torch")
    return _is_deployed_torch_placeholder(current) or torch_namespace_owned(root_module)



def publish_loaded_aliases(root_module=None):
    _native.publish_loaded_aliases(root_module)
    if root_module is not None:
        for attr, canonical in (
            ("torch_compat", "jittor.compat.torch"),
            ("torch_fsdp2_compat", "jittor.compat.fsdp2"),
            ("torch_shim", "jittor.compat.shim"),
            ("triton_shim", "jittor.compat.triton"),
        ):
            module = sys.modules.get(canonical)
            if module is not None:
                setattr(root_module, attr, module)


def install_aliases(root_module=None):
    _native.install_aliases(root_module)
    publish_loaded_aliases(root_module)
    return dict(ALIASES)
