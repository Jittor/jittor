"""Python index conversion is shared by tensor reads, writes and steps."""

import operator

import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime import host_cache


@pytest.fixture(params=["cpu", "accelerator"])
def device(request):
    if request.param == "cpu":
        return "cpu"
    if jt.compiler.has_acl and jt.flags.use_cuda:
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("accelerator required")


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_slice_bound_values_follow_parent_and_alias_writes(device, dtype):
    bounds = torch.tensor([0, 1, -1, 2, 9], dtype=dtype, device=device)
    bounds.sync()
    lo, hi, step = bounds[1:][0], bounds[2], bounds[3]
    assert (operator.index(lo), operator.index(hi), operator.index(step)) == (1, -1, 2)
    x = torch.arange(20, device=device, dtype=torch.int32).reshape(2, 10).clone()
    np.testing.assert_array_equal(x[:, lo:hi:step].cpu().numpy(), [[1, 3, 5, 7], [11, 13, 15, 17]])
    x[:, lo:hi] = 7
    expected = np.arange(20).reshape(2, 10)
    expected[:, 1:-1] = 7
    np.testing.assert_array_equal(x.cpu().numpy(), expected)
    if device != "cpu":
        assert host_cache._get_parent_snap_list(bounds, allow_sync=False) == [0, 1, -1, 2, 9]
    bounds[1:2].fill_(4)
    assert operator.index(bounds[1]) == 4
    assert operator.index(lo) == 4


def test_index_conversion_keeps_capture_and_external_storage_guards(device):
    bounds = torch.tensor([1, 3, 0], dtype=torch.int64, device=device)
    bounds.sync()
    index = bounds[1]
    with jt.flag_scope(keep_graph=2):
        assert host_cache.try_index_from_view(index) is None
    with pytest.raises(ValueError, match="step"):
        _ = list(range(8))[::bounds[2]]
    assert bounds.data_ptr()
    assert host_cache.try_index_from_view(index) is None
    assert operator.index(index) == 3
