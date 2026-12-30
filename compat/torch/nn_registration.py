"""Write parameter slots and route attribute assignment for the Torch module type."""
from .nn_adoption import sequential_module_setattr_step, sync_sequential_modules_attr


def register_parameter(self, name, param):
    """Register a tensor or placeholder on the module that owns the slot."""
    owner = type(self)._nn_frontend_owner
    # An explicit registration can also publish a typed tensor supplied by
    # a third-party layer without wrapping it in Parameter first.
    if param is not None and not isinstance(param, owner.var_type):
        raise TypeError("registered parameter must be a tensor or None")
    attributes = vars(self)
    parameters = attributes.setdefault("_parameter_names", set())
    # A placeholder assigned before a parameter does not set its registration
    # order. Replacing an already registered parameter preserves that order.
    if (name in attributes and name not in parameters
            and not isinstance(attributes[name], owner.module_or_var)):
        del attributes[name]
    parameters.add(name)
    attributes.setdefault("_non_parameter_names", set()).discard(name)
    attributes.setdefault("_buffer_names", set()).discard(name)
    attributes.setdefault("_non_persistent_buffer_names", set()).discard(name)
    object.__setattr__(self, name, param)


def module_setattr(module, name, value):
    owner = type(module)._nn_frontend_owner
    attributes = vars(module)
    if attributes.get("_native_parameter_construction", False):
        return owner.native_module.__setattr__(module, name, value)
    tv = type(value)
    sync_sequential_modules = False
    if isinstance(module, owner.sequential_type) and isinstance(name, str):
        handled, sync_sequential_modules = sequential_module_setattr_step(module, owner, attributes, name, value, tv)
        if handled:
            return
    if tv is int or tv is float or tv is bool or tv is str or tv is bytes:
        object.__setattr__(module, name, value)
        return
    if value is None:
        if name in attributes.get("_parameter_names", ()):
            return module.register_parameter(name, None)
        return owner.native_module.__setattr__(module, name, value)
    if getattr(tv, "_torch_is_buffer", False) and not name.startswith("_"):
        module.register_buffer(name, value, persistent=getattr(value, "persistent", True))
        return
    param_type = owner.Parameter
    if tv is param_type or tv is owner.tensor_type or isinstance(value, owner.var_type):
        if tv is param_type or isinstance(value, param_type):
            # The override owns the final write, including replacement through
            # _parameters in construction contexts such as init_empty_weights.
            return module.register_parameter(name, value)
        if (not name.startswith("_") and name not in attributes.get("_buffer_names", ())
                and name not in attributes.get("_parameter_names", ())):
            attributes.setdefault("_non_parameter_names", set()).add(name)
        object.__setattr__(module, name, value)
        return
    # torch registers a submodule when one is first assigned. A
    # name that held something else until then -- diffusers writes
    # `self.mid_block = None` and builds the block later -- is registered at
    # that point, after everything registered in between. Attributes keep the
    # position of their first assignment, so move the name to the end: without
    # it `named_parameters()` listed an SD UNet's mid block before its up
    # blocks, where torch lists it after, and anything pairing parameters by
    # position paired the wrong ones.
    if isinstance(value, owner.native_module):
        if name in attributes and not isinstance(attributes[name], owner.module_or_var):
            del attributes[name]
        return owner.native_module.__setattr__(module, name, value)
    object.__setattr__(module, name, value)
    if sync_sequential_modules:
        sync_sequential_modules_attr(module, attributes)
