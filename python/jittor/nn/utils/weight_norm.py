"""Weight-normalization reparameterization for Jittor modules."""

import jittor as jt
from jittor import nn


def _normalize_dim(value, dim):
    if dim is None or dim == -1:
        return None
    ndim = value.ndim
    if dim < 0:
        dim += ndim
    if dim < 0 or dim >= ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                -ndim, ndim - 1, dim
            )
        )
    return dim


def _norm_except_dim(value, dim):
    dim = _normalize_dim(value, dim)
    if dim is None:
        return jt.sqrt((value * value).sum())
    axes = tuple(axis for axis in range(value.ndim) if axis != dim)
    if not axes:
        return value.abs()
    return jt.sqrt((value * value).sum(axes, keepdims=True))


def _normalized_weight(direction, gain, dim):
    if dim == 0:
        from jittor.backends.cuda.kernels.nn.weight_norm_cuda import weight_norm_rows

        result = weight_norm_rows(direction, gain)
        if result is not None:
            return result
    return direction * (gain / _norm_except_dim(direction, dim))


def _ensure_reparam_hook(module):
    functions = getattr(module, "_reparam_fns", None)
    if functions is not None:
        return functions

    functions = []
    module._reparam_fns = functions

    # A module used to hold ONE pre-forward hook, so this had to read whatever
    # hook was already there, save it, and call it itself -- and then put it
    # back on removal. Modules now keep an ordered table of hooks, so just add
    # one and keep the handle.
    def dispatch(owner, *args):
        for function in tuple(owner._reparam_fns):
            function(owner)

    dispatch._jittor_reparam_dispatch = True
    module._reparam_handle = module.register_forward_pre_hook(dispatch)
    return functions


def _restore_previous_hook(module):
    # Remove OUR hook by handle. It used to call remove_pre_forward_hook(),
    # which drops every pre-forward hook on the module -- including hooks that
    # belong to somebody else.
    handle = getattr(module, "_reparam_handle", None)
    if handle is not None:
        handle.remove()
    for name in ("_reparam_fns", "_reparam_handle"):
        if hasattr(module, name):
            delattr(module, name)


class WeightNorm:
    """Recompute one normalized module parameter before every forward call."""

    def __init__(self, name, dim):
        self.name = name
        self.dim = dim

    def compute_weight(self, module):
        gain = getattr(module, self.name + "_g")
        direction = getattr(module, self.name + "_v")
        return _normalized_weight(direction, gain, self.dim)

    def load_parametrized_checkpoint(self, module, state, prefix, *args):
        legacy = (prefix + self.name + "_g", prefix + self.name + "_v")
        stem = prefix + "parametrizations." + self.name
        parametrized = (stem + ".original0", stem + ".original1")
        if all(key in state for key in parametrized) and not any(key in state for key in legacy):
            for old_key, new_key in zip(legacy, parametrized):
                state[old_key] = state.pop(new_key)

    @staticmethod
    def apply(module, name, dim):
        functions = _ensure_reparam_hook(module)
        if any(
            isinstance(function, WeightNorm) and function.name == name for function in functions
        ):
            raise RuntimeError(
                "Cannot register two weight_norm hooks on the same parameter {}".format(name)
            )

        weight = getattr(module, name)
        normalized_dim = _normalize_dim(weight, dim)
        function = WeightNorm(name, normalized_dim)
        delattr(module, name)
        # The two halves are parameters: the checkpoint stores them, the
        # optimizer trains them, `.to()` has to move them. A plain `setattr`
        # only gets that when the assigned Var carries no tag, and these are
        # clones of the weight -- a tagged weight puts them in
        # `_non_parameter_names`, after which `load_state_dict` skips the
        # checkpoint's `weight_g`/`weight_v` and the model silently runs on
        # whatever the clones happened to hold. `register_parameter` says so
        # explicitly, which is what torch's `weight_norm` does by assigning
        # `nn.Parameter` objects.
        gain = _norm_except_dim(weight, normalized_dim).clone().detach().start_grad()
        direction = weight.clone().detach().start_grad()
        _set_parameter(module, name + "_g", gain)
        _set_parameter(module, name + "_v", direction)
        function.load_hook = module.register_load_state_dict_pre_hook(
            function.load_parametrized_checkpoint
        )
        functions.append(function)
        function(module)
        return function

    def remove(self, module):
        weight = self.compute_weight(module).detach().clone()
        weight.start_grad()
        self.load_hook.remove()
        weight.persistent = True
        delattr(module, self.name)
        delattr(module, self.name + "_g")
        delattr(module, self.name + "_v")
        _set_parameter(module, self.name, weight)

    def __call__(self, module, inputs=None):
        weight = self.compute_weight(module)
        weight.persistent = False
        setattr(module, self.name, weight)


def _set_parameter(module, name, value):
    """Assign a Var as a parameter, however the module supports that.

    `register_parameter` is the explicit form; a module that predates it (or a
    plain object) falls back to the attribute assignment.
    """
    register = getattr(module, "register_parameter", None)
    if register is None:
        setattr(module, name, value)
    else:
        register(name, value)


def weight_norm(module, name, dim):
    """Apply weight normalization to ``module.<name>``."""

    WeightNorm.apply(module, name, dim)
    return module


def remove_weight_norm(module, name="weight"):
    """Remove the weight-normalization hook for ``module.<name>``."""

    functions = getattr(module, "_reparam_fns", ())
    for function in tuple(functions):
        if isinstance(function, WeightNorm) and function.name == name:
            function.remove(module)
            functions.remove(function)
            if not functions:
                _restore_previous_hook(module)
            return module
    raise ValueError("weight_norm of '{}' not found in {}".format(name, module))


__all__ = ["WeightNorm", "jt", "nn", "remove_weight_norm", "weight_norm"]
