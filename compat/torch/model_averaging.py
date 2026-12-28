"""Base protocol for user-defined distributed model averaging strategies."""
from abc import ABC, abstractmethod
from types import ModuleType

from .context import get_install_context


class ModelAverager(ABC):
    """Track a process group and step counter for a concrete averaging algorithm."""

    def __init__(self, process_group=None):
        if process_group is None:
            import jittor as jt
            dist = get_install_context(jt).state["distributed_api"]["dist"]
            if not dist.is_initialized():
                raise TypeError("The default process group is not initialized")
            process_group = dist.group.WORLD
        self.process_group = process_group
        self.step = 0

    @abstractmethod
    def average_parameters(self, params):
        """Apply the subclass averaging rule to the supplied parameters."""
        raise NotImplementedError


def install_model_averaging(module_map, algorithms):
    name = "torch.distributed.algorithms.model_averaging"
    package = module_map.setdefault(name, ModuleType(name))
    package.__path__ = []
    algorithms.model_averaging = package
    path = name + ".averagers"
    module = module_map.setdefault(path, ModuleType(path))
    package.averagers = module
    module.ModelAverager = ModelAverager
    module.__all__ = ["ModelAverager"]
