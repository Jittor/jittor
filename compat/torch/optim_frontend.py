"""Independent optimizer types reusing native update implementations."""

from types import ModuleType, MappingProxyType
from collections.abc import Mapping
from .frontend import tensor_frontend
from .context import get_install_context
import jittor as jt


class _TrackedParamList(list):
    """List subclass tracking all in-place mutations for O(1) optimizer slot cache validation."""
    __slots__ = ("_version",)

    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        obj._version = 0
        return obj

    def __init__(self, iterable=()):
        super().__init__(iterable)
        self._version = 0

    def __setitem__(self, index, value):
        try:
            super().__setitem__(index, value)
        finally:
            self._version += 1

    def __delitem__(self, index):
        try:
            super().__delitem__(index)
        finally:
            self._version += 1

    def append(self, value):
        try:
            super().append(value)
        finally:
            self._version += 1

    def extend(self, values):
        try:
            super().extend(values)
        finally:
            self._version += 1

    def insert(self, index, value):
        try:
            super().insert(index, value)
        finally:
            self._version += 1

    def pop(self, index=-1):
        try:
            return super().pop(index)
        finally:
            self._version += 1

    def remove(self, value):
        try:
            super().remove(value)
        finally:
            self._version += 1

    def clear(self):
        try:
            super().clear()
        finally:
            self._version += 1

    def reverse(self):
        try:
            super().reverse()
        finally:
            self._version += 1

    def sort(self, *, key=None, reverse=False):
        try:
            super().sort(key=key, reverse=reverse)
        finally:
            self._version += 1

    def __iadd__(self, values):
        try:
            return super().__iadd__(values)
        finally:
            self._version += 1

    def __imul__(self, count):
        try:
            return super().__imul__(count)
        finally:
            self._version += 1

    def __getstate__(self):
        return self._version

    def __setstate__(self, state):
        self._version = int(state) if isinstance(state, int) else 0


def _group_parameters(params):
    # A Tensor is iterable along its first dimension, but as a group's
    # "params" value it represents one parameter, including for scalars.
    return _TrackedParamList((params,)) if isinstance(params, jt.Var) else _TrackedParamList(params)


def _ensure_tracked_param_lists(groups):
    for pg in groups:
        pl = pg.get("params")
        if pl is not None and type(pl) is not _TrackedParamList:
            pg["params"] = _TrackedParamList(pl)


def _adopt_published_gradients(self, groups):
    # A gradient belongs to its Tensor, including when it was produced before
    # this optimizer owned it. Keep the published objects themselves: clipping,
    # clearing and another optimizer must observe the same gradient storage.
    published = [(pg, [getattr(parameter, "_torch_grad", None)
                       for parameter in pg["params"]])
                 for pg in groups]
    if any(isinstance(gradient, jt.Var)
           for _, gradients in published for gradient in gradients):
        for pg, gradients in published:
            pg["grads"] = gradients
        object.__setattr__(self, "_Optimizer__zero_grad", False)


def add_param_group(self, param_group):
    if not isinstance(param_group, dict):
        raise TypeError("param_group must be a dict")
    param_group["params"] = _group_parameters(param_group["params"])
    state = get_install_context(jt).state["optimizer_frontend_native"]
    with tensor_frontend(state["tensor_type"]):
        self._native_add_param_group(param_group)
    # Native Adagrad appends a copy. Torch keeps the caller's mapping live.
    if self.param_groups[-1] is not param_group:
        param_group.update(self.param_groups[-1])
        self.param_groups[-1] = param_group
    _ensure_tracked_param_lists((param_group,))
    _adopt_published_gradients(self, (param_group,))


def initialize_base(self, params, lr, *args, **kwargs):
    state = get_install_context(jt).state["optimizer_frontend_native"]
    tensor_type = state["tensor_type"]
    if isinstance(params, tensor_type._frontend_backend.Var):
        raise TypeError("optimizer params must be an iterable of tensors or parameter groups")
    params = list(params)
    params = [dict(group, params=_group_parameters(group["params"]))
              if isinstance(group, Mapping) else group for group in params]
    with tensor_frontend(tensor_type):
        state["base_init"](self, params, lr, *args, **kwargs)
    _ensure_tracked_param_lists(self.param_groups)
    _adopt_published_gradients(self, self.param_groups)


def _initialize_algorithm(name, instance, args, kwargs):
    state = get_install_context(jt).state["optimizer_frontend_native"]
    with tensor_frontend(state["tensor_type"]):
        state["algorithms"][name](instance, *args, **kwargs)


def initialize_sgd(self, params, lr, momentum=0, weight_decay=0, dampening=0, nesterov=False,
                   *, maximize=False, foreach=None, fused=None):
    if foreach and fused:
        raise RuntimeError("`fused` and `foreach` cannot be `True` together.")
    maximize = bool(maximize)
    result = _initialize_algorithm("SGD", self,
        (params, lr, momentum, weight_decay, dampening, nesterov),
        {"torch_math": True, "fused": fused, "maximize": maximize})
    self.foreach = foreach
    for group in self.param_groups:
        group.setdefault("maximize", maximize)
        group.setdefault("foreach", foreach)
        group.setdefault("fused", fused)
    return result


def initialize_adam(self, *args, **kwargs):
    return _initialize_algorithm("Adam", self, args, kwargs)


def initialize_adamw(self, *args, **kwargs):
    return _initialize_algorithm("AdamW", self, args, kwargs)


def initialize_rmsprop(self, *args, **kwargs):
    return _initialize_algorithm("RMSprop", self, args, kwargs)


def initialize_adan(self, *args, **kwargs):
    return _initialize_algorithm("Adan", self, args, kwargs)


def adagrad_defaults(self):
    """Torch exposes only the public hyperparameter defaults."""
    return self._adagrad_defaults


def initialize_adagrad(self, params, lr=1e-2, lr_decay=0, weight_decay=0,
                       initial_accumulator_value=0, eps=1e-10, foreach=None, *,
                       maximize=False, differentiable=False, fused=None):
    return _initialize_algorithm("Adagrad", self,
        (params, lr, lr_decay, weight_decay, initial_accumulator_value, eps, foreach),
        dict(maximize=maximize, differentiable=differentiable, fused=fused))


_ALGORITHM_INITIALIZERS = {
    "SGD": initialize_sgd, "Adam": initialize_adam, "AdamW": initialize_adamw,
    "RMSprop": initialize_rmsprop, "Adan": initialize_adan,
    "Adagrad": initialize_adagrad,
}


def make_optimizer_frontend(native, tensor_type):
    module = ModuleType("torch.optim")
    module.__package__ = "torch.optim"
    module.__path__ = []
    setattr(module, "_native_optimizer_module", native)
    get_install_context(tensor_type._frontend_backend).state["optimizer_frontend_native"] = MappingProxyType({
        "tensor_type": tensor_type,
        "base_init": native.Optimizer.__init__,
        "algorithms": MappingProxyType({name: getattr(native, name).__init__
                                       for name in _ALGORITHM_INITIALIZERS if hasattr(native, name)}),
    })

    base = type("Optimizer", (native.Optimizer,), {
        "__module__": "torch.optim",
        "__init__": initialize_base,
        "add_param_group": add_param_group,
        "_native_add_param_group": native.Optimizer.add_param_group,
    })
    setattr(module, "Optimizer", base)
    for name in ("SGD", "Adam", "AdamW", "RMSprop", "Adan", "Adagrad"):
        algorithm = getattr(native, name, None)
        if algorithm is None:
            continue
        # Native super() calls traverse this MRO through the frontend base,
        # whose state/closure adapters can be installed without changing the
        # original Optimizer or any native algorithm class dictionary.
        attributes = {
            "__module__": "torch.optim",
            "__init__": _ALGORITHM_INITIALIZERS[name],
            "add_param_group": add_param_group,
            "_native_add_param_group": algorithm.add_param_group,
        }
        if name == "Adagrad":
            attributes["defaults"] = property(adagrad_defaults)
        setattr(module, name, type(name, (algorithm, base), attributes))
    for name in ("opt_grad", "LRScheduler", "LambdaLR"):
        if hasattr(native, name):
            setattr(module, name, getattr(native, name))
    setattr(module, "__all__", [name for name in vars(module) if not name.startswith("_")])
    return module
