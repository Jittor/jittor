"""Zero-sized dimension slicing, storage offsets, and empty-slice autograd."""
import numpy as np
import jittor as jt

from _helpers.common import JittorTestCase
from _helpers.device_types import instantiate_device_type_tests


class TestEmptySliceStorageOffset(JittorTestCase):
    def test_zero_dim_negative_and_out_of_bounds_slices(self, device):
        for dtype in ("int32", "int64", "float32"):
            x = jt.zeros((1, 0), dtype=dtype)
            cases = [
                (slice(None), slice(-630, None)),
                (slice(None), slice(-10, -5)),
                (slice(None), slice(10, None)),
                (slice(None), slice(2, 5)),
                (slice(None), slice(-630, None, 2)),
                (slice(None), slice(None, None, -1)),
                (slice(None), slice(-10, -20, -1)),
            ]
            for idx in cases:
                with self.subTest(dtype=dtype, idx=idx):
                    y = x[idx]
                    y.sync()
                    self.assertEqual(tuple(y.shape), (1, 0))
                    self.assertEqual(str(y.dtype), dtype)
                    self.assertEqual(int(y._storage_offset()), 0)
                    self.assertEqual(y.numpy().shape, (1, 0))

        # Exact Bark coarse-acoustics concatenation pattern with empty history.
        prefix = jt.arange(8, dtype="int32").reshape(1, 8)
        marker = jt.full((1, 1), 10000, dtype="int32")
        x_coarse = jt.zeros((1, 0), dtype="int32")
        combined = jt.concat([prefix, marker, x_coarse[:, -630:]], dim=1)
        np.testing.assert_array_equal(
            combined.numpy(),
            np.concatenate([np.arange(8, dtype=np.int32).reshape(1, 8), np.array([[10000]], dtype=np.int32)], axis=1),
        )

    def test_zero_dim_slice_on_offset_empty_view_preserves_offset(self, device):
        base = jt.arange(8, dtype="int32").reshape(2, 4)
        empty = base[:, 4:]
        empty.sync()
        self.assertEqual(tuple(empty.shape), (2, 0))
        self.assertEqual(int(empty._storage_offset()), 4)

        for sl in (slice(-630, None), slice(-2, None), slice(10, None), slice(2, 5)):
            with self.subTest(sl=sl):
                sub = empty[:, sl]
                sub.sync()
                self.assertEqual(tuple(sub.shape), (2, 0))
                self.assertEqual(int(sub._storage_offset()), 4)

        transposed_empty = base.transpose(1, 0)[:, 2:]
        sub_t = transposed_empty[:, -630:]
        sub_t.sync()
        self.assertEqual(tuple(sub_t.shape), (4, 0))

    def test_mixed_zero_and_nonzero_dims_and_end_slices(self, device):
        x0 = jt.zeros((0, 5), dtype="float32")
        for idx, expected_shape in (
            ((slice(None), slice(2, 4)), (0, 2)),
            ((slice(None), slice(-630, None)), (0, 5)),
            ((slice(-630, None), slice(2, None)), (0, 3)),
            ((slice(10, 20), 2), (0,)),
        ):
            with self.subTest(kind="zero_lead", idx=idx):
                y = x0[idx]
                y.sync()
                self.assertEqual(tuple(y.shape), expected_shape)
                self.assertGreaterEqual(int(y._storage_offset()), 0)
                self.assertEqual(y.numpy().shape, expected_shape)

        x = jt.arange(8, dtype="float32").reshape(2, 4)
        for idx, expected_shape, expected_off in (
            ((slice(None), slice(4, None)), (2, 0), 4),
            ((1, slice(4, None)), (0,), 8),
            ((slice(None), slice(10, None)), (2, 0), 4),
            ((slice(None), slice(3, 1)), (2, 0), 3),
        ):
            with self.subTest(kind="end_empty", idx=idx):
                y = x[idx]
                y.sync()
                self.assertEqual(tuple(y.shape), expected_shape)
                self.assertEqual(int(y._storage_offset()), expected_off)
                self.assertEqual(y.numpy().shape, expected_shape)

    def test_setitem_and_grad_on_zero_dim_and_negative_step_empty_slices(self, device):
        x_empty = jt.zeros((2, 0), dtype="float32")
        for sl in (slice(-630, None), slice(10, None), slice(None, None, -1)):
            with self.subTest(kind="zero_dim", sl=sl):
                y = x_empty[:, sl]
                dx = jt.grad(y.sum(), x_empty)
                self.assertEqual(tuple(dx.shape), (2, 0))
                self.assertEqual(dx.numpy().shape, (2, 0))

                rhs = jt.zeros((2, 0), dtype="float32")
                updated = x_empty.setitem((slice(None), sl), rhs)
                du, dr = jt.grad(updated.sum(), [x_empty, rhs])
                self.assertEqual(tuple(updated.shape), (2, 0))
                self.assertEqual(tuple(du.shape), (2, 0))
                self.assertEqual(tuple(dr.shape), (2, 0))

        # Clamped empty negative-step slices on non-empty tensors must not wrap
        # start=-1 back to size-1 when building backward setitem slices.
        x = jt.arange(5, dtype="float32")
        for sl in (slice(-10, -20, -1), slice(-10, 2, -1), slice(1, 3, -1)):
            with self.subTest(kind="neg_step_empty", sl=sl):
                y = x[sl]
                self.assertEqual(tuple(y.shape), (0,))
                dx = jt.grad(y.sum(), x)
                np.testing.assert_array_equal(dx.numpy(), np.zeros(5, dtype=np.float32))

    def test_non_contiguous_strided_getitem_matches_numpy(self, device):
        # Exercises the non-contiguous input fallback when a 5-D view's strides
        # exceed packed NanoVector capacity or when sliced on inner axes.
        arr = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
        t = jt.array(arr).transpose(3, 1, 2, 0)
        expected = arr.transpose(3, 1, 2, 0)
        for idx in (
            1,
            slice(1, 4),
            (slice(1, 4), slice(None), slice(None), slice(None)),
            (2, slice(0, 2), slice(None), slice(None)),
        ):
            with self.subTest(idx=idx):
                got = t[idx]
                np.testing.assert_array_equal(got.numpy(), expected[idx])


instantiate_device_type_tests(TestEmptySliceStorageOffset, globals())
