"""Torch distribution owners delegating mathematics to native distributions."""

import inspect
from types import ModuleType
from typing import Any, cast

from .distribution_adapters import DistributionAdapterState
from .api_delegates import bind_delegates
from .context import get_install_context
from .distribution_api import (
    DISTRIBUTION_FUNCTIONS, RelaxedBernoulli, RelaxedOneHotCategorical, TransformedDistribution,
)


from jittor.distributions._constraints import _Constraint, _DependentProperty


class _Dependent(_Constraint):
    def __init__(self, *, is_discrete=NotImplemented, event_dim=NotImplemented):
        self._discrete = is_discrete
        self._dimension = event_dim

    @property
    def is_discrete(self):
        if self._discrete is NotImplemented:
            raise NotImplementedError(".is_discrete cannot be determined statically")
        return self._discrete

    @property
    def event_dim(self):
        if self._dimension is NotImplemented:
            raise NotImplementedError(".event_dim cannot be determined statically")
        return self._dimension

    def check(self, value):
        raise ValueError("Cannot determine validity of dependent constraint")

    def __call__(self, *, is_discrete=NotImplemented, event_dim=NotImplemented):
        return type(self)(
            is_discrete=self._discrete if is_discrete is NotImplemented else is_discrete,
            event_dim=self._dimension if event_dim is NotImplemented else event_dim,
        )


def is_dependent(constraint):
    return isinstance(constraint, (_Dependent, _DependentProperty))


class _OneHot(_Constraint):
    is_discrete = True
    event_dim = 1

    def check(self, value):
        binary = (value == 0) | (value == 1)
        return binary.all(dim=-1) & (value.sum(dim=-1) == 1)


class _Multinomial(_Constraint):
    is_discrete = True
    event_dim = 1

    def __init__(self, upper_bound):
        self.upper_bound = upper_bound

    def check(self, value):
        return (value >= 0).all(dim=-1) & (value.sum(dim=-1) <= self.upper_bound)


def make_distribution_frontend(native, target):
    module = ModuleType("torch.distributions")
    module.__package__ = "torch.distributions"
    module.__path__ = []
    facade = cast(Any, module)
    facade._native_distribution_module = native
    state = DistributionAdapterState(native, target)
    facade._distribution_adapter_state = state
    bind_delegates(get_install_context(target), "distribution_functions", {
        name: getattr(native, name) for name in DISTRIBUTION_FUNCTIONS
        if name in native.__all__
    })

    for name in native.__all__:
        if name in ("RelaxedBernoulli", "RelaxedOneHotCategorical"):
            continue
        value = getattr(native, name)
        if isinstance(value, type) and issubclass(value, native.Distribution):
            value = state.adapt(value)
        elif isinstance(value, ModuleType):
            child = ModuleType("torch.distributions." + name)
            # ModuleType.__dir__ lists instance attributes only. Native module
            # subclasses also own class-level constraints and static factories.
            for attribute in sorted(set(dir(value)) | set(dir(type(value)))):
                if not attribute.startswith("__"):
                    setattr(child, attribute, getattr(value, attribute))
            if name == "constraints":
                child.dependent = _Dependent()
                child.is_dependent = is_dependent
                child.one_hot = _OneHot()
                child.multinomial = _Multinomial
            value = child
        elif inspect.isfunction(value):
            value = DISTRIBUTION_FUNCTIONS[name]
        setattr(module, name, value)
    facade.ExponentialFamily = state.exponential_family
    facade.TransformedDistribution = type("TransformedDistribution", (
        TransformedDistribution, facade.Distribution,
    ), {"__module__": "torch.distributions.transformed_distribution",
        "__doc__": TransformedDistribution.__doc__, "_distributions": facade})
    for implementation, suffix in ((RelaxedBernoulli, "relaxed_bernoulli"),
                                   (RelaxedOneHotCategorical, "relaxed_categorical")):
        public = type(implementation.__name__, (implementation, facade.TransformedDistribution),
                      {"__module__": "torch.distributions." + suffix, "__doc__": implementation.__doc__})
        setattr(module, implementation.__name__, public)
    facade.__all__ = [*native.__all__, "ExponentialFamily", "TransformedDistribution"]
    return module
