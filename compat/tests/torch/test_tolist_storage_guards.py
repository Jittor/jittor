"""Small device list snapshots are private, versioned and capture-aware."""

import numpy as np
import pytest
import torch

import jittor as jt
from jittor._runtime import host_cache


class _Vector:
    ndim = 1
    placement_backend = 2
    dtype = "int32"
    var_ptr = 41
    version = (1, 2, 0)
    reads = 0

    def numel(self):
        return 3

    def _storage_is_contiguous(self):
        return True

    def _host_cache_version(self):
        return self.version

    _step_guarded_storage_version = _host_cache_version

    def numpy(self):
        self.reads += 1
        return np.arange(3) + self.version[-1]


def test_snapshot_shared_with_iteration_but_never_with_the_caller():
    x = _Vector()
    a = host_cache.try_small_tolist(x)
    a[0] = 99
    assert host_cache.try_small_tolist(x) == [0, 1, 2]
    assert host_cache._get_parent_snap_list(x, allow_sync=False) == [0, 1, 2]
    assert x.reads == 1
    x.version = (1, 2, 1)
    assert host_cache.try_small_tolist(x) == [1, 2, 3]
    assert x.reads == 2
    with jt.flag_scope(keep_graph=2):
        assert host_cache.try_small_tolist(x) is None
    x.version = ()
    assert host_cache.try_small_tolist(x) is None
    assert x.reads == 2


def test_cached_iteration_values_cannot_bypass_ownership_checks():
    x = _Vector()
    assert host_cache._get_parent_snap_list(x, allow_sync=True) == [0, 1, 2]
    x._step_guarded_storage_version = lambda: ()
    assert host_cache.try_small_tolist(x) is None
    assert x.reads == 1


def test_float_lists_do_not_probe_the_integer_cache(monkeypatch):
    def unexpected(_):
        pytest.fail("float input consulted the integer iteration cache")

    monkeypatch.setattr(host_cache, "try_small_tolist", unexpected)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor([0.25, -2.5], device=device)
    assert x.tolist() == [0.25, -2.5]


def test_writable_foreign_array_and_multidimensional_values_stay_live():
    arr = np.arange(6, dtype=np.int32)
    t = torch.from_numpy(arr)
    assert t.tolist() == arr.tolist()
    arr[1] = 44
    assert t.tolist() == arr.tolist()
    assert t.reshape(2, 3).tolist() == arr.reshape(2, 3).tolist()
    assert t[1].tolist() == 44


def test_accelerator_alias_write_and_storage_escape():
    if jt.compiler.has_acl and jt.flags.use_cuda:
        device = "npu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("accelerator required")
    x = torch.arange(8, dtype=torch.int32, device=device)
    x.sync()
    first = x.tolist()
    first.clear()
    assert x.tolist() == list(range(8))
    assert host_cache._get_parent_snap_list(x, allow_sync=False) == list(range(8))
    x[1:3].fill_(10)
    assert x.tolist() == [0, 10, 10, 3, 4, 5, 6, 7]
    assert x.data_ptr()
    assert host_cache.try_small_tolist(x) is None
