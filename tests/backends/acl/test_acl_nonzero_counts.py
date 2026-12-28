"""Coordinate results stay independent when their extent readback is shared."""

from itertools import permutations

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels.ops import _nonzero as nz


class Layout:
    def __init__(self, shape, strides, offset=0):
        self.shape = shape
        self.strides = strides
        self.offset = offset

    def _storage_offset(self):
        return self.offset

    def _storage_strides(self):
        return self.strides

    def _storage_is_contiguous(self):
        return True


@pytest.mark.parametrize("axes", permutations(range(3)))
def test_dense_and_permuted_slice_layouts(axes):
    shape, strides = (7, 5, 4), (20, 4, 1)
    parent = Layout(shape, strides, 9)
    chosen, i, j = axes
    for bucket in range(shape[chosen]):
        x = Layout((shape[i], shape[j]), (strides[i], strides[j]), 9 + bucket * strides[chosen])
        assert nz._slice_axis(parent, x) == (chosen, bucket)


@pytest.mark.parametrize("shape,strides,offset", [
    ((5, 4), (4, 1), -1), ((5, 4), (4, 1), 140),
    ((5, 4), (4, 1), 3), ((5, 4), (0, 1), 20),
    ((5, 4), (4, -1), 20), ((4, 4), (4, 1), 20),
])
def test_unproven_views_decline(shape, strides, offset):
    assert nz._slice_axis(Layout((7, 5, 4), (20, 4, 1)), Layout(shape, strides, offset)) is None


def test_count_cache_separates_mutations_and_is_bounded():
    def entry(n):
        return nz._count_entry((1, 2, n), 0, (7, 5, 4), (20, 4, 1), 0, 2)

    first = entry(1)
    assert entry(1) is first and entry(2) is not first
    for i in range(3, 18):
        entry(i)
    assert nz._count_entry.cache_info().currsize <= 8
    assert entry(1) is not first


def test_cpu_slices_cannot_populate_the_device_count_cache():
    with jt.runtime.scope(use_cuda=0), jt.no_grad():
        parent = jt.ones((7, 5, 4), "int32")
        parent.sync()
        before = nz._count_entry.cache_info()
        assert nz._slice_count(parent[1]) is None
        assert nz._count_entry.cache_info() == before


@pytest.fixture
def acl():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        yield


@pytest.mark.parametrize("dtype", ["int32", "int64", "bool", "float32"])
def test_public_coordinates_include_empty_and_noncontiguous_input(acl, dtype):
    src = np.array([[0, 3, 4], [0, 0, 0], [5, 0, 0]], dtype=dtype)
    for a in [src, np.zeros_like(src), src[:0]]:
        x = jt.array(a, dtype=dtype).transpose(0, 1)
        y = x.nonzero()
        assert y.is_stop_grad()
        np.testing.assert_array_equal(y.numpy(), np.argwhere(a.T))
        got = jt.where(x)
        assert len(got) == 2
        for coords, expected in zip(got, np.nonzero(a.T)):
            np.testing.assert_array_equal(coords.numpy(), expected)


def test_batched_count_has_no_coordinate_alias_and_tracks_writes(acl):
    with jt.no_grad():
        src = np.arange(7 * 5 * 4, dtype="int32").reshape(7, 5, 4) % 3
        base = (jt.array(src) + 0).stop_grad()
        base.sync()
        nz._count_entry.cache_clear()
        for i in [1, 2, 0, 1, 2]:
            view = base[i]
            result = view.nonzero()
            np.testing.assert_array_equal(result.numpy(), np.argwhere(src[i]))
            result[0, 0] = 99
            result.sync()
        assert nz._count_entry.cache_info().hits >= 3
        assert nz._slice_count(base[1]) == np.count_nonzero(src[1])
        assert nz._slice_count(base[2].transpose(0, 1)) == np.count_nonzero(src[2])
        base[2] = 0
        assert tuple(base[2].nonzero().shape) == (0, 2)
        with jt.flag_scope(keep_graph=2):
            assert nz._slice_count(base[1]) is None
        assert base.raw_ptr
        assert nz._slice_count(base[1]) is None
