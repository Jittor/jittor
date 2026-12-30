"""Publish Torch worker APIs without mutating Python's multiprocessing modules."""

import multiprocessing as _stdlib_mp
from types import ModuleType

from ..fidelity import Fidelity, register_api_bindings
from ..namespace import native_module_facade
from .cuda import api as _api


# Both import paths must resolve to the same pickleable top-level function.
spawn = _api._api_mp_spawn


def _publish(module, bindings, detail, level=Fidelity.APPROXIMATE):
    vars(module).update(bindings)
    module.__all__ = getattr(module, "__all__", ()) + tuple(bindings)
    register_api_bindings(module, module.__name__, bindings, level, detail)


def install(context):
    # resource_tracker needs multiprocessing.spawn to remain a module with
    # get_executable(). Only the Torch parent exposes a callable named spawn.
    parent = native_module_facade(_stdlib_mp, "torch.multiprocessing")
    workers = {
        "spawn": spawn,
        "start_processes": _api._api_mp_start_processes,
        "ProcessContext": _api.ProcessContext,
        "ProcessException": _api.ProcessException,
        "ProcessRaisedException": _api.ProcessRaisedException,
        "ProcessExitedException": _api.ProcessExitedException,
    }
    detail = "Launch workers and propagate their errors using Python process contexts."
    _publish(parent, workers, detail)
    _publish(parent, {
        "get_all_sharing_strategies": _api._api_mp_get_all_sharing_strategies,
        "get_sharing_strategy": _api._api_mp_get_sharing_strategy,
        "set_sharing_strategy": _api._api_mp_set_sharing_strategy,
    }, "Process-local sharing preference for compatibility.")
    context.target_namespace.multiprocessing = context.registry.publish(parent.__name__, parent)

    child = ModuleType("torch.multiprocessing.spawn")
    _publish(child, workers, detail)
    context.registry.publish(child.__name__, child, bind_parent=False)

    reductions = ModuleType("torch.multiprocessing.reductions")
    _publish(reductions, {
        "StorageWeakRef": _api.StorageWeakRef,
        "reduce_tensor": _api._api_mp_reductions_reduce_tensor,
        "rebuild_tensor": _api._api_mp_reductions_rebuild_tensor,
    }, "Limited Python storage identity and tensor reconstruction helpers.")
    _publish(reductions, {"rebuild_cuda_tensor": _api._api_mp_reductions_rebuild_cuda_tensor},
             "CUDA IPC reconstruction is unavailable.", Fidelity.UNIMPLEMENTED)
    context.registry.publish(reductions.__name__, reductions)
