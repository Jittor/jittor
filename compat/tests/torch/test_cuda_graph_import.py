"""CUDA graph annotations can be evaluated without pretending to capture work."""

import pickle
import typing

import pytest
import torch
from jittor.compat.torch.fidelity import Fidelity, fidelity_of


def test_graph_annotation_is_a_stable_explicit_refusal():
    def capture(graph: torch.cuda.CUDAGraph) -> torch.cuda.graph:
        return torch.cuda.graph(graph)

    cls = typing.get_type_hints(capture)["return"]
    assert cls is torch.cuda.graph
    assert pickle.loads(pickle.dumps(cls)) is cls
    record = fidelity_of("torch.cuda.graph")
    assert record.implementation is cls and record.level is Fidelity.UNIMPLEMENTED


@pytest.mark.parametrize("mode", ["global", "thread_local", "relaxed"])
def test_graph_never_runs_the_body_or_changes_streams(mode):
    previous = torch.cuda.current_stream()
    entered = []
    with pytest.raises(NotImplementedError, match="torch.cuda.graph"):
        with torch.cuda.graph(object(), pool=1, stream=None, capture_error_mode=mode):
            entered.append(True)
    assert not entered and torch.cuda.current_stream() is previous
