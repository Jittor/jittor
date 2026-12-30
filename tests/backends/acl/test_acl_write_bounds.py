"""An invalid coordinate must never reach an ACL write primitive."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def isolated_index_cache(monkeypatch):
    from collections import OrderedDict
    from jittor.backends.acl.kernels.ops import setitem_op

    monkeypatch.setattr(setitem_op, "_SINGLE_AXIS_NORM_CACHE", OrderedDict())


@pytest.fixture
def device():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    with jt.flag_scope(use_cuda=1), jt.no_grad(), forbid_backend_fallbacks():
        yield


@pytest.mark.parametrize("dtype,bad", [
    ("int32", -5), ("int32", 4), ("int64", -5), ("int64", 4),
    ("int64", 2**32), ("int64", -(2**32)), ("int64", 2**63 - 1),
    ("int64", -(2**63)),
])
@pytest.mark.parametrize("paired", [False, True])
def test_bad_coordinate_leaves_inputs_unchanged(device, dtype, bad, paired):
    original = np.arange(12, dtype=np.float32).reshape(4, 3)
    rows = np.array([0, bad], dtype=dtype)
    values = np.full((2,) if paired else (2, 3), 99, dtype=np.float32)
    x, value = jt.array(original.copy()), jt.array(values.copy())
    row = jt.array(rows.copy(), dtype=dtype)
    index = (row, jt.array([1, 2], dtype=dtype)) if paired else row
    jt.sync([x, row, value])
    with pytest.raises(IndexError, match="Index out of range"):
        x[index] = value
    np.testing.assert_array_equal(x.numpy(), original)
    np.testing.assert_array_equal(value.numpy(), values)
    np.testing.assert_array_equal(row.numpy(), rows)
    # Reuse this very index holder after the failure, including both valid
    # boundaries. A rejected write must not poison the stream or its cache.
    row.assign(jt.array([-4, 3], dtype=dtype))
    x[index] = value
    expected = original.copy()
    expected[([-4, 3], [1, 2]) if paired else [-4, 3]] = values
    np.testing.assert_array_equal(x.numpy(), expected)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_cached_index_is_checked_again_after_assign(device, dtype):
    x = jt.zeros((2, 4), dtype="float32")
    values = jt.ones((2, 2), dtype="float32")
    index = jt.array([-4, -1], dtype=dtype)
    x[:, index] = values
    expected = np.array([[1, 0, 0, 1]] * 2, dtype=np.float32)
    np.testing.assert_array_equal(x.numpy(), expected)
    index.assign(jt.array([1, 4], dtype=dtype))
    with pytest.raises(IndexError, match="Index out of range"):
        x[:, index] = values
    np.testing.assert_array_equal(x.numpy(), expected)


def test_bad_broadcast_column_keeps_base_and_source(device):
    data = np.arange(12, dtype=np.float32).reshape(4, 3)
    base = jt.array(data.copy())
    rows = jt.array([[0], [-1]], dtype="int32")
    cols = jt.array([[0, 2**32]], dtype="int64")
    source = jt.array([3.0, 5.0])
    with pytest.raises(IndexError, match="Index out of range"):
        jt.setitem(base, (rows, cols), source).sync()
    np.testing.assert_array_equal(base.numpy(), data)
    np.testing.assert_array_equal(source.numpy(), [3.0, 5.0])


def test_empty_index_is_a_noop(device):
    data = np.arange(12, dtype=np.float32).reshape(4, 3)
    x = jt.array(data.copy())
    rows = jt.array(np.empty((0,), dtype=np.int64), dtype="int64")
    result = jt.setitem(x, rows, jt.zeros((0, 3), dtype="float32"))
    np.testing.assert_array_equal(result.numpy(), data)
    np.testing.assert_array_equal(x.numpy(), data)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_normalization_uses_current_index_and_dimension(dtype):
    from jittor.backends.acl.kernels.ops.setitem_op import normalize_acl_single_axis_index

    with jt.flag_scope(use_cuda=0):
        index = jt.array([-4, -1, 0, 3], dtype=dtype)
        norm = normalize_acl_single_axis_index(index, 4)
        np.testing.assert_array_equal(norm.numpy(), [0, 3, 0, 3])
        np.testing.assert_array_equal(
            normalize_acl_single_axis_index(index, 5).numpy(), [1, 4, 0, 3])
        with pytest.raises(IndexError, match="Index out of range"):
            normalize_acl_single_axis_index(index, 3)
        index.assign(jt.array([0, 4, 1, 2], dtype=dtype))
        with pytest.raises(IndexError, match="Index out of range"):
            normalize_acl_single_axis_index(index, 4)


def test_normalization_preserves_wide_bounds():
    from jittor.backends.acl.kernels.ops.setitem_op import normalize_acl_single_axis_index

    with jt.flag_scope(use_cuda=0):
        for bad in (2**32, -(2**32), 2**63 - 1, -(2**63)):
            index = jt.array(np.array([bad], dtype=np.int64), dtype="int64")
            with pytest.raises(IndexError, match="Index out of range"):
                normalize_acl_single_axis_index(index, 4)


@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_normalized_write_coordinates_validate_every_replay(dtype):
    from jittor.backends.acl.kernels.ops.setitem_op import normalize_acl_single_axis_index

    def normalize(index):
        return normalize_acl_single_axis_index(index, 4)

    with jt.flag_scope(use_cuda=0), jt.no_grad():
        step = jt.capture_step(normalize, record=False)
        try:
            for raw in ([-4, 0], [2, -3], [-1, 1], [0, -2]):
                result = step(jt.array(raw, dtype=dtype))
                np.testing.assert_array_equal(result.numpy(), np.asarray(raw) % 4)
            assert step.refused is None
            assert step.stats["replayed"] > 0
            bad = 2**32 if dtype == "int64" else 4
            with pytest.raises(IndexError, match="Index out of range"):
                step(jt.array(np.array([0, bad], dtype=dtype), dtype=dtype))
            np.testing.assert_array_equal(step(jt.array([-2, 3], dtype=dtype)).numpy(), [2, 3])
        finally:
            step.invalidate()


def test_dynamic_write_index_refuses_replay_before_validation():
    from jittor.backends.acl.kernels.ops.setitem_op import normalize_acl_single_axis_index

    def normalize(index):
        return normalize_acl_single_axis_index(index + 1, 4)

    with jt.flag_scope(use_cuda=0), jt.no_grad():
        step = jt.capture_step(normalize, record=False)
        try:
            for raw in (0, 1, -2):
                actual = step(jt.array([raw], dtype="int32"))
                np.testing.assert_array_equal(actual.numpy(), [(raw + 1) % 4])
            assert "dynamic ACL write indices" in step.refused
            with pytest.raises(IndexError, match="Index out of range"):
                step(jt.array([3], dtype="int32"))
        finally:
            step.invalidate()
