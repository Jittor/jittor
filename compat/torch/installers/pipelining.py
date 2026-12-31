"""Publish ``torch.distributed.pipelining`` with single-stage schedules."""
from __future__ import absolute_import

from .. import pipelining as _pipelining
from ..fidelity import Fidelity, register_api_bindings


_PUBLIC = (
    "Pipe", "PipeInfo", "PipeliningShapeError", "PipelineStage",
    "Schedule1F1B", "ScheduleDualPipeV", "ScheduleGPipe",
    "SplitPoint", "TensorChunkSpec", "build_stage", "pipeline", "pipe_split",
)

_SUBMODULES = (
    ("torch.distributed.pipelining._IR",
     ("Pipe", "PipeInfo", "SplitPoint", "pipeline", "pipe_split")),
    ("torch.distributed.pipelining.schedules",
     ("ScheduleGPipe", "Schedule1F1B", "ScheduleDualPipeV")),
    ("torch.distributed.pipelining.stage", ("PipelineStage", "build_stage")),
    ("torch.distributed.pipelining._utils", ("PipeliningShapeError",)),
    ("torch.distributed.pipelining.microbatch",
     ("TensorChunkSpec", "split_args_kwargs_into_chunks", "merge_chunks")),
)

_DETAIL = (
    "Implements forward-only pipelining for a single stage (ScheduleGPipe, Schedule1F1B) "
    "with microbatch shape validation: whole-batch inputs are split into microbatches, "
    "validated against mb_args/mb_kwargs, executed in order, and merged. Multi-stage "
    "partitioning, multi-rank activation transfer, and backward passes are refused "
    "with NotImplementedError."
)


def install(ctx):
    module = ctx.registry.ensure("torch.distributed.pipelining", package=True)
    module.__doc__ = _pipelining.__doc__
    module.__all__ = tuple(_PUBLIC)
    for name in _PUBLIC:
        setattr(module, name, getattr(_pipelining, name))
    for module_name, names in _SUBMODULES:
        child = ctx.registry.ensure(module_name)
        for name in names:
            setattr(child, name, getattr(_pipelining, name))
    register_api_bindings(
        module, "torch.distributed.pipelining",
        ("pipeline", "Pipe", "PipelineStage", "ScheduleGPipe", "Schedule1F1B",
         "ScheduleDualPipeV", "build_stage", "SplitPoint"),
        Fidelity.APPROXIMATE, _DETAIL)
