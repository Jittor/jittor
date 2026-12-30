"""Mixed ACL indexing keeps scalar, broadcast and empty axes distinct."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.acl.kernels import tensor
from jittor.backends.acl.kernels.ops._slices import normalize_indices
from jittor.backends.acl.kernels.ops.getitem_op import GetItemACL


_DATA = np.arange(120, dtype=np.float32).reshape(2, 3, 4, 5)
_COLUMNS = np.array([2, -1, 2, 0], dtype=np.int32)
_MASK = np.array([False, True, True, False])


@pytest.mark.parametrize("index", [_COLUMNS, _MASK])
def test_scalar_and_vector_coordinates(index):
    x = jt.array(_DATA)
    items = normalize_indices((-1, slice(None), jt.array(index)), x.shape)
    coordinates = GetItemACL().expand_single_tensor_index(x, items)
    assert coordinates is not None
    # Scalar selection removes axis zero first, as in x[-1][:, index].
    actual = _DATA[tuple(i.numpy() for i in coordinates)]
    np.testing.assert_array_equal(actual, _DATA[-1][:, index])


def test_wide_scalar_survives_coordinate_expansion():
    # Only the scalar and the short vector are materialized, never a 16 GiB tensor.
    class ShapeOnly:
        placement_backend = -1
        shape = ((1 << 31) + 4, 2)

    x = ShapeOnly()
    items = normalize_indices((-1, jt.array([1, 0])), x.shape)
    scalar, vector = GetItemACL().expand_single_tensor_index(x, items)
    assert scalar.numpy().dtype == np.int64
    np.testing.assert_array_equal(scalar.numpy(), [x.shape[0] - 1] * 2)
    np.testing.assert_array_equal(vector.numpy(), [1, 0])


def test_scalar_after_ellipsis_uses_its_expanded_axis():
    x = jt.array(_DATA)
    rows = np.array([0, 2, 0], dtype=np.int32)
    items = normalize_indices((slice(None), jt.array(rows), ..., -1), x.shape)
    coordinates = GetItemACL().expand_single_tensor_index(x, items)
    np.testing.assert_array_equal(_DATA[tuple(i.numpy() for i in coordinates)], _DATA[..., -1][:, rows, :])


def test_mask_and_scalar_bounds_checked_even_when_selection_is_empty():
    x = jt.array(_DATA)
    with pytest.raises(IndexError, match="boolean index length"):
        GetItemACL().execute(x, (1, slice(None), jt.zeros((3,), dtype="bool")))
    with pytest.raises(IndexError, match="out of bounds"):
        GetItemACL().execute(x, (2, slice(None), jt.zeros((4,), dtype="bool")))


def test_newaxis_consumes_the_broadcast_block_once():
    x = jt.array(_DATA)
    i, j = jt.array([1, 0]), jt.array([2, 0])
    insert = tensor._get_insert_positions
    assert insert(x, (i, j, None)) == [1]
    assert insert(x, (None, i, None, j)) == [1, 2]
    assert insert(x, (i.reshape(2, 1), None, j)) == [2]
    assert insert(x, (slice(None), i, j, None)) == [2]
    assert insert(x, (None, i, slice(None), j, None)) == [1, 3]
    assert insert(x, (i, j, Ellipsis, None)) == [3]
    assert insert(x, (True, None, slice(None))) == [0]


@pytest.fixture
def acl():
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL device required")
    with jt.runtime.scope(use_cuda=1), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)


@pytest.mark.parametrize("index", [_COLUMNS, _MASK, np.zeros(4, dtype=bool), _COLUMNS[:0]])
def test_mixed_scalar_vector_values_and_gradient(acl, index):
    x = jt.array(_DATA).start_grad()
    y = x[-1, :, jt.array(index)]
    expected = _DATA[-1][:, index]
    assert tuple(y.shape) == expected.shape
    weights = np.arange(1, expected.size + 1, dtype=np.float32).reshape(expected.shape)
    dx = jt.grad((y * jt.array(weights)).sum(), x)
    grad = np.zeros_like(_DATA)
    np.add.at(grad[-1], (slice(None), index), weights)
    jt.sync([dx, y], device_sync=True)
    assert y.device == dx.device == x.device
    np.testing.assert_array_equal(y.numpy(), expected)
    np.testing.assert_array_equal(dx.numpy(), grad)


def test_paired_indices_and_new_axes(acl):
    x = jt.array(_DATA).start_grad()
    rows, cols = np.array([1, 0], np.int32), np.array([2, 0], np.int32)
    i, j = jt.array(rows), jt.array(cols)
    for actual, expected in [
        (x[i, j, None], _DATA[rows, cols, None]),
        (x[None, i, None, j], _DATA[None, rows, None, cols]),
        (x[i, j, ..., None], _DATA[rows, cols, ..., None]),
        (x[i.reshape(2, 1), None, j], _DATA[rows[:, None], None, cols]),
    ]:
        assert tuple(actual.shape) == expected.shape
        np.testing.assert_array_equal(actual.numpy(), expected)


def test_acl_multi_index_bool_mask_composite_broadcast_grad_and_int64_bounds(monkeypatch):
    """Regressions for Astra PR #19092 P1-1, P1-2, P1-3:
    1) Multiple advanced indices with 1-D bool mask + int index + trailing slice
       convert the bool mask via nonzero() instead of casting True/False to 1/0.
    2) Broadcasted advanced indices x[i, j, :] work under Ascend310P composite
       backward (_grad_index_composite) with nonuniform upstream gradients.
    3) Mixed int64 index preserves 64-bit coordinates (never truncates 2**32 -> 0)."""
    import importlib
    import numpy as np
    import jittor as jt
    if not getattr(jt.compiler, "has_acl", False):
        return
    gi_mod = importlib.import_module("jittor.backends.acl.kernels.ops.getitem_op")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        # P1-1: x[mask, j, :] with mask=[True, True], j=[0, 1]
        x = jt.arange(24).reshape(2, 3, 4).float32()
        mask = jt.array(np.array([True, True], dtype=np.bool_))
        j = jt.array(np.array([0, 1], dtype=np.int32), dtype="int32")
        y = x[mask, j, :]
        expected = np.arange(24, dtype=np.float32).reshape(2, 3, 4)[[0, 1], [0, 1], :]
        np.testing.assert_allclose(y.numpy(), expected)

        # P1-2: Broadcasted i=(2,1), j=(2,) with composite backward forced (Ascend310P path)
        orig_avail = gi_mod.kernel_available
        monkeypatch.setattr(
            gi_mod, "kernel_available",
            lambda name: False if name == "IndexPutImplAccumulate" else orig_avail(name),
        )
        xg = jt.arange(24).reshape(2, 3, 4).float32().start_grad()
        ii = jt.array(np.array([[0], [1]], dtype=np.int32), dtype="int32")
        jj = jt.array(np.array([0, 0], dtype=np.int32), dtype="int32")  # repeated coord
        yg = xg[ii, jj, :]
        up = jt.arange(1, 17).reshape(2, 2, 4).float32()
        dx = jt.grad((yg * up).sum(), xg).numpy()
        exp_dx = np.zeros((2, 3, 4), dtype=np.float32)
        up_np = up.numpy()
        np.add.at(exp_dx, (np.array([[0, 0], [1, 1]]), np.array([[0, 0], [0, 0]]), slice(None)), up_np)
        np.testing.assert_allclose(dx, exp_dx)
        monkeypatch.undo()

        # P1-3: Mixed int64 index keeps 64-bit dtype (not truncated to int32)
        fn = gi_mod.GetItemACL()
        idx64 = jt.array(np.array([1], dtype=np.int64), dtype="int64")
        expanded = fn.expand_single_tensor_index(x, (0, slice(None), idx64))
        assert expanded is not None and len(expanded) == 3
        assert all(str(t.dtype) == "int64" for t in expanded), [str(t.dtype) for t in expanded]

def test_acl_bool_multi_index_implicit_and_explicit_trailing_match_fwd_bwd():
    """P1: x[mask, j], x[mask, j, :], and x[mask, j, ...] must produce identical values & gradients."""
    import numpy as np
    if not getattr(jt.compiler, "has_acl", 0):
        pytest.skip("ACL required")
    with jt.runtime.scope(use_cuda=1):
        base_np = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        mask_np = np.array([True, True], dtype=bool)
        j_np = np.array([0, 1], dtype=np.int32)
        expected = base_np[mask_np, j_np]
        w_np = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
        exp_grad = np.zeros_like(base_np)
        exp_grad[0, 0] = w_np[0]
        exp_grad[1, 1] = w_np[1]

        for expr in (
            lambda a, m, j: a[m, j],
            lambda a, m, j: a[m, j, :],
            lambda a, m, j: a[m, j, ...],
        ):
            a = jt.array(base_np).start_grad()
            m = jt.array(mask_np)
            j = jt.array(j_np)
            out = expr(a, m, j)
            np.testing.assert_array_equal(out.numpy(), expected)
            (g,) = jt.grad((out * jt.array(w_np)).sum(), [a])
            np.testing.assert_allclose(g.numpy(), exp_grad, atol=0.0)

        # P2: Incompatible broadcast shapes raise ValueError (not accidental TypeError on None)
        x = jt.arange(24, dtype="float32").reshape(2, 3, 4)
        with pytest.raises((ValueError, IndexError, RuntimeError)):
            _ = x[jt.array([0, 1], dtype="int32"), jt.array([0, 1, 2], dtype="int32"), :]
