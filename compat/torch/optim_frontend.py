"""Independent optimizer types reusing native update implementations."""

from types import ModuleType, MappingProxyType
from collections.abc import Mapping
from .frontend import tensor_frontend
from .optimizer_hooks import OptimizerHooks
from .context import get_install_context
import itertools
import jittor as jt

_TRACKED_PARAM_LIST_UID = itertools.count(1)


class _TrackedParamList(list):
    """List subclass tracking all in-place mutations for O(1) optimizer slot cache validation."""
    __slots__ = ("_version", "_uid", "_index_ver", "_index", "__weakref__")

    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        obj._version = 0
        obj._uid = next(_TRACKED_PARAM_LIST_UID)
        obj._index_ver = -1
        obj._index = None
        return obj

    def __init__(self, iterable=()):
        super().__init__(iterable)
        self._version = 0
        self._index_ver = -1
        self._index = None

    def _rebuild_index(self):
        idx_map = {}
        for i, p in enumerate(self):
            k = id(p)
            prev = idx_map.get(k)
            if prev is None:
                idx_map[k] = i
            elif type(prev) is int:
                idx_map[k] = (prev, i)
            else:
                idx_map[k] = prev + (i,)
        self._index = idx_map
        self._index_ver = self._version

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
        self._uid = next(_TRACKED_PARAM_LIST_UID)
        self._index_ver = -1
        self._index = None


def _ordered_adamw_update(p, grad, m, v, steps, i, lr, beta1, beta2, decay, eps, maximize):
    """Preserve observable write order when AdamW operands can share storage."""
    with jt.no_grad():
        if maximize:
            grad = -grad
        old = steps[i]
        if type(old) is jt.Var:
            old = old.copy()
        exposed = isinstance(old, jt.Var) or getattr(old, "counter", None) is not None
        steps[i] = (float(old) if exposed else int(old)) + 1
        if decay:
            p.mul_(1 - lr * decay)
        # Keep the live gradient reference between in-place moment operations.
        # PyTorch reads it after v.mul_ when grad aliases exp_avg_sq.
        if m.dtype != grad.dtype:
            raise RuntimeError(f"expected dtype {m.dtype} for end but got dtype {grad.dtype}")
        m.lerp_(grad, 1 - beta1)
        v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        # Even the bias correction can change when step aliases a moment.
        step = float(steps[i])
        bc2_sqrt = (1 - beta2 ** step) ** 0.5
        if jt.flags.use_cuda and str(p.dtype) == "float32":
            denom = v.sqrt() * (1.0 / bc2_sqrt) + eps
        else:
            denom = v.sqrt() / bc2_sqrt + eps
        p.addcdiv_(m, denom, value=-lr / (1 - beta1 ** step))


def _prepare_group(group, existing, differentiable=False):
    params = group["params"]
    if isinstance(params, (set, frozenset)):
        raise TypeError(
            "optimizer parameters need to be organized in ordered collections, "
            "but the ordering of tensors in sets will change between runs. "
            "Please use a list instead.")
    # A Tensor is iterable along its first dimension, but as a group's
    # "params" value it represents one parameter, including for scalars.
    params = _TrackedParamList((params,) if isinstance(params, jt.Var) else params)
    if any(isinstance(p, tuple) for p in params):
        if not all(isinstance(p, tuple) for p in params):
            raise ValueError("all optimizer params should be with/without names. "
                             "Some param names are missing")
        names, tensors = [], []
        for name, tensor in params:
            names.append(name)
            tensors.append(tensor)
        group["param_names"] = names
        params = _TrackedParamList(tensors)
    named = "param_names" in group
    if existing and named != ("param_names" in existing[0]):
        how = "with" if named else "without"
        raise ValueError("all optimizer param groups should be with/without names. "
                         f"cannot add param group {how} names to the optimizer")
    for param in params:
        if not isinstance(param, jt.Var):
            raise TypeError("optimizer can only optimize Tensors, but one of the "
                            f"params is {type(param).__name__}")
        if not differentiable and not (getattr(param, "is_leaf", True)
                                       or getattr(param, "retains_grad", False)):
            raise ValueError("can't optimize a non-leaf Tensor")
    group["params"] = params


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
    _prepare_group(param_group, self.param_groups, getattr(self, "differentiable", False))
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
    if params and not isinstance(params[0], Mapping):
        params = [{"params": params}]
    groups = []
    for group in params:
        if not isinstance(group, Mapping):
            raise TypeError("optimizer parameter groups must be dictionaries")
        group = dict(group)
        _prepare_group(group, groups, getattr(self, "differentiable", False))
        groups.append(group)
    with tensor_frontend(tensor_type):
        state["base_init"](self, groups, lr, *args, **kwargs)
    _ensure_tracked_param_lists(self.param_groups)
    _adopt_published_gradients(self, self.param_groups)


def _initialize_algorithm(name, instance, args, kwargs):
    state = get_install_context(jt).state["optimizer_frontend_native"]
    with tensor_frontend(state["tensor_type"]):
        state["algorithms"][name](instance, *args, **kwargs)


def _validate_fused_options(foreach, fused, differentiable):
    # Torch 2.11 checks constructor keywords, not per-group overrides or
    # restored checkpoint metadata.
    if foreach and fused:
        raise RuntimeError("`fused` and `foreach` cannot be `True` together.")
    if fused and differentiable:
        raise RuntimeError("`fused` does not support `differentiable`")


def initialize_sgd(self, params, lr, momentum=0, weight_decay=0, dampening=0, nesterov=False,
                   *, maximize=False, foreach=None, differentiable=False, fused=None):
    _validate_fused_options(foreach, fused, differentiable)
    self.differentiable = differentiable
    maximize = bool(maximize)
    result = _initialize_algorithm("SGD", self,
        (params, lr, momentum, weight_decay, dampening, nesterov),
        {"torch_math": True, "fused": fused, "maximize": maximize})
    self.foreach = foreach
    for group in self.param_groups:
        for key in ("momentum", "dampening", "weight_decay", "nesterov",
                    "differentiable", "maximize", "foreach", "fused"):
            group.setdefault(key, getattr(self, key))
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
    _validate_fused_options(foreach, fused, differentiable)
    self.differentiable = differentiable
    return _initialize_algorithm("Adagrad", self,
        (params, lr, lr_decay, weight_decay, initial_accumulator_value, eps, foreach),
        dict(maximize=maximize, differentiable=differentiable, fused=fused))


_ALGORITHM_INITIALIZERS = {
    "SGD": initialize_sgd, "Adam": initialize_adam, "AdamW": initialize_adamw,
    "RMSprop": initialize_rmsprop, "Adan": initialize_adan,
    "Adagrad": initialize_adagrad,
}


def load_algorithm_state_dict(self, state_dict):
    # Native overrides accept "state" and delegate to the frontend base.
    # Keep their legacy checkpoint migrations while exposing Torch's keyword.
    return self._native_load_state_dict(state_dict)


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

    base = type("Optimizer", (OptimizerHooks, native.Optimizer), {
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
        if "load_state_dict" in vars(algorithm):
            attributes["load_state_dict"] = load_algorithm_state_dict
            attributes["_native_load_state_dict"] = algorithm.load_state_dict
        if name == "Adagrad":
            attributes["defaults"] = property(adagrad_defaults)
            # Torch execution hints share the native dense arithmetic.
            from jittor.optim.algorithms.adagrad import validate_adagrad_hyperparameters
            attributes["_validate_options"] = staticmethod(validate_adagrad_hyperparameters)
        setattr(module, name, type(name, (algorithm, base), attributes))
    for name in ("opt_grad", "LRScheduler", "LambdaLR"):
        if hasattr(native, name):
            setattr(module, name, getattr(native, name))
    setattr(module, "__all__", [name for name in vars(module) if not name.startswith("_")])
    return module
