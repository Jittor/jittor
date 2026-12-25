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
                jt.sync([updated, du, dr])
                self.assertEqual(tuple(updated.shape), (2, 0))
                self.assertEqual(tuple(du.shape), (2, 0))
                self.assertEqual(tuple(dr.shape), (2, 0))
                self.assertEqual(updated.numpy().shape, (2, 0))
                self.assertEqual(du.numpy().shape, (2, 0))
                self.assertEqual(dr.numpy().shape, (2, 0))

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
            slice(None, None, -1),
            (slice(None, None, -2), slice(None, None, -1), slice(None), slice(None)),
        ):
            with self.subTest(idx=idx):
                got = t[idx]
                np.testing.assert_array_equal(got.numpy(), expected[idx])

    def test_reverse_slice_reinference_with_pending_where_index(self, device):
        # Pending jt.where has shape (-1,) on initial infer_shape() and resolves
        # to (1,) on re-inference; reverse slice bounds must stay idempotent.
        x_np = np.arange(3, dtype=np.float32).reshape(3, 1)
        x = jt.array(x_np)
        idx = jt.where(jt.array([True]))[0]
        y = x[::-1, idx]
        np.testing.assert_array_equal(y.numpy(), x_np[::-1, [0]])

        x2 = jt.array(x_np)
        idx2 = jt.where(jt.array([True]))[0]
        y2 = x2[::-1, idx2]
        w = jt.array(np.array([[1.0], [2.0], [3.0]], dtype=np.float32)).stop_grad()
        dx = jt.grad((y2 * w).sum(), x2)
        np.testing.assert_array_equal(dx.numpy(), np.array([[3.0], [2.0], [1.0]], dtype=np.float32))

        base = jt.zeros((3, 1), dtype="float32")
        idx3 = jt.where(jt.array([True]))[0]
        val = jt.array(np.array([[10.0], [20.0], [30.0]], dtype=np.float32))
        out = base.setitem((slice(None, None, -1), idx3), val)
        np.testing.assert_array_equal(out.numpy(), np.array([[30.0], [20.0], [10.0]], dtype=np.float32))

    def test_empty_view_past_block_end_preserves_offset_and_storage_identity(self, device):
        # For shape (2, 4096), x[2:, 2048:] has shape (0, 2048) and logical
        # storage offset 10240 (> 8192 elements in the backing block). Both
        # default SFRLAllocator and SharedAllocator (use_sfrl_allocator=0) must
        # preserve logical offset/identity and release cleanly.
        for use_sfrl in (1, 0):
            with self.subTest(use_sfrl=use_sfrl), jt.flag_scope(use_sfrl_allocator=use_sfrl):
                x = jt.arange(2 * 4096, dtype="float32").reshape(2, 4096)
                x.sync()
                base_addr = int(x._storage_address)
                v = x[2:, 2048:]
                v.sync()
                self.assertEqual(tuple(v.shape), (0, 2048))
                self.assertEqual(int(v._storage_offset()), 10240)
                self.assertEqual(int(v._storage_address), base_addr + 10240 * 4)
                self.assertEqual(v.numpy().shape, (0, 2048))

                # Chained empty view preserves logical offset relative to parent.
                v2 = v[:, 16:]
                v2.sync()
                self.assertEqual(tuple(v2.shape), (0, 2032))
                self.assertEqual(int(v2._storage_offset()), 10256)
                self.assertEqual(int(v2._storage_address), base_addr + 10256 * 4)

                # Underlying flat storage view stays bounded by the real 8192-element block.
                flat = v._storage_flat_view()
                self.assertEqual(tuple(flat.shape), (2 * 4096,))
                np.testing.assert_array_equal(flat.numpy()[:8], np.arange(8, dtype=np.float32))

                # Verify `.data` readback preserves the backing allocation,
                # logical offset, and flat storage contents (and on CUDA returns
                # a NumPy-owned empty host array without exposing device memory).
                arr_view = v.data
                self.assertEqual(arr_view.shape, (0, 2048))
                if device == "cuda":
                    self.assertTrue(arr_view.flags["OWNDATA"])
                    self.assertNotEqual(arr_view.__array_interface__["data"][0], base_addr)
                    self.assertNotEqual(arr_view.__array_interface__["data"][0], base_addr + 10240 * 4)
                    self.assertEqual(int(v._storage_address), base_addr + 10240 * 4)
                self.assertEqual(int(v._storage_offset()), 10240)
                flat_after_data = v._storage_flat_view()
                self.assertEqual(tuple(flat_after_data.shape), (2 * 4096,))
                np.testing.assert_array_equal(flat_after_data.numpy()[:8], np.arange(8, dtype=np.float32))
                del arr_view, flat_after_data, flat

                # Repeated migrate_to_cpu() must be idempotent on host-resident
                # storage and preserve offset/capacity and address stability.
                v.migrate_to_cpu()
                cpu_addr = int(v._storage_address)
                v.migrate_to_cpu()
                self.assertEqual(int(v._storage_address), cpu_addr)
                self.assertEqual(int(v._storage_offset()), 10240)
                self.assertEqual(int(v2._storage_offset()), 10256)
                flat_after_mig = v._storage_flat_view()
                self.assertEqual(tuple(flat_after_mig.shape), (2 * 4096,))
                np.testing.assert_array_equal(flat_after_mig.numpy()[:8], np.arange(8, dtype=np.float32))
                del flat_after_mig

                # Drop the parent so ONLY empty views (v, v2) survive, then
                # round-trip across devices (asserting residency + idempotency);
                # then drop v2 so v is sole owner and round-trip again.
                del x
                jt.gc()
                if device == "cuda":
                    v.migrate_to_gpu()
                    gpu_addr = int(v._storage_address)
                    self.assertNotEqual(gpu_addr, cpu_addr)
                    v.migrate_to_gpu()
                    self.assertEqual(int(v._storage_address), gpu_addr)
                    self.assertEqual(int(v._storage_offset()), 10240)
                    self.assertEqual(int(v2._storage_offset()), 10256)
                    v.migrate_to_cpu()
                    cpu_addr2 = int(v._storage_address)
                    self.assertNotEqual(cpu_addr2, gpu_addr)
                    self.assertEqual(int(v._storage_offset()), 10240)
                    self.assertEqual(int(v2._storage_offset()), 10256)
                    flat_pair = v._storage_flat_view()
                    self.assertEqual(tuple(flat_pair.shape), (2 * 4096,))
                    np.testing.assert_array_equal(flat_pair.numpy()[:8], np.arange(8, dtype=np.float32))
                    del flat_pair

                    del v2
                    jt.gc()
                    v.migrate_to_gpu()
                    sole_gpu_addr = int(v._storage_address)
                    self.assertNotEqual(sole_gpu_addr, cpu_addr2)
                    v.migrate_to_gpu()
                    self.assertEqual(int(v._storage_address), sole_gpu_addr)
                    self.assertEqual(int(v._storage_offset()), 10240)
                    v.migrate_to_cpu()
                    sole_cpu_addr = int(v._storage_address)
                    self.assertNotEqual(sole_cpu_addr, sole_gpu_addr)
                    v.migrate_to_cpu()
                    self.assertEqual(int(v._storage_address), sole_cpu_addr)
                    self.assertEqual(int(v._storage_offset()), 10240)
                    flat_sole = v._storage_flat_view()
                    self.assertEqual(tuple(flat_sole.shape), (2 * 4096,))
                    np.testing.assert_array_equal(flat_sole.numpy()[:8], np.arange(8, dtype=np.float32))
                    del flat_sole
                    del v
                else:
                    del v2, v
                jt.gc()

        # Pending empty view whose source shrinks via sole-owner migration
        # before the view materializes must adopt the source's new capacity
        # (covering both SFRL and DelayFree/array host-staged allocations).
        if device == "cuda":
            for make_big, slice_row, extra_flags in (
                (lambda: jt.arange(2 * 4096, dtype="float32").reshape(2, 4096), 0, {}),
                (
                    lambda: jt.array(np.arange(2 * 4096, dtype=np.float32).reshape(2, 4096)),
                    1,
                    {"use_cuda_host_allocator": 0},
                ),
            ):
                with self.subTest(slice_row=slice_row), jt.flag_scope(
                    use_sfrl_allocator=1, **extra_flags
                ):
                    big = make_big()
                    big.sync()
                    half = big[slice_row:slice_row + 1, :]
                    half.sync()
                    self.assertEqual(int(half._storage_offset()), slice_row * 4096)
                    pending_empty = half[1:, 1024:]
                    del big
                    jt.gc()
                    half.migrate_to_cpu()
                    self.assertEqual(int(half._storage_offset()), 0)
                    pending_empty.sync()
                    self.assertEqual(int(pending_empty._storage_offset()), 4096 + 1024)
                    expected_head = np.arange(slice_row * 4096, slice_row * 4096 + 8, dtype=np.float32)
                    flat_shrunk = pending_empty._storage_flat_view()
                    self.assertEqual(tuple(flat_shrunk.shape), (4096,))
                    np.testing.assert_array_equal(flat_shrunk.numpy()[:8], expected_head)
                    del flat_shrunk, half
                    jt.gc()
                    pending_empty.migrate_to_gpu()
                    pending_empty.migrate_to_cpu()
                    self.assertEqual(int(pending_empty._storage_offset()), 4096 + 1024)
                    flat_after = pending_empty._storage_flat_view()
                    self.assertEqual(tuple(flat_after.shape), (4096,))
                    np.testing.assert_array_equal(flat_after.numpy()[:8], expected_head)
                    del flat_after, pending_empty
                    jt.gc()

            # Unbacked empty view with nonzero logical offset under SharedAllocator
            # must preserve its logical offset across migrate_to_cpu().
            with jt.flag_scope(use_sfrl_allocator=0):
                empty_src = jt.empty((0, 5), dtype="float32")
                empty_src.sync()
                empty_off = empty_src[:, 2:]
                empty_off.sync()
                self.assertEqual(int(empty_off._storage_offset()), 2)
                empty_off.migrate_to_cpu()
                self.assertEqual(int(empty_off._storage_offset()), 2)
                del empty_off, empty_src
                jt.gc()


instantiate_device_type_tests(TestEmptySliceStorageOffset, globals())
