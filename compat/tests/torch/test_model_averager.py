"""Model averaging extension contract, independent of any training library."""
import importlib
import inspect
import pickle

import pytest
import torch
import torch.distributed as dist


def test_model_averager_contract():
    from torch.distributed.algorithms.model_averaging.averagers import ModelAverager
    api = importlib.import_module("torch.distributed.algorithms.model_averaging")
    assert api.averagers.ModelAverager is ModelAverager
    assert dist.algorithms.model_averaging is api
    assert pickle.loads(pickle.dumps(ModelAverager)) is ModelAverager
    assert inspect.isabstract(ModelAverager)
    with pytest.raises(TypeError):
        ModelAverager()

    class Average(ModelAverager):
        def average_parameters(self, params):
            self.step += 1
            return sum(params) / len(params)

    group = object()
    avg = Average(process_group=group)
    assert avg.process_group is group and avg.step == 0
    result = avg.average_parameters([torch.tensor([1.]), torch.tensor([5.])])
    assert result.item() == 3 and avg.step == 1
    with pytest.raises(NotImplementedError):
        super(Average, avg).average_parameters([])


def test_model_averager_default_group(tmp_path):
    # Destroying WORLD can affect later distributed tests in the same worker.
    from _helpers.child_process import run_python_child

    script = """
import sys
import pytest
import torch.distributed as dist
from torch.distributed.algorithms.model_averaging.averagers import ModelAverager


class Average(ModelAverager):
    def average_parameters(self, params):
        raise NotImplementedError


assert not dist.is_initialized()
with pytest.raises(TypeError):
    Average()
dist.init_process_group("gloo", rank=0, world_size=1, init_method=sys.argv[1])
try:
    assert Average().process_group is dist.group.WORLD
finally:
    dist.destroy_process_group()
"""
    result = run_python_child(["-c", script, (tmp_path / "init").as_uri()])
    assert result.returncode == 0, result.stderr
