"""Native metadata-only Vars: shape inference must never materialize bytes.

Run in native Jittor mode, independently of the Torch compatibility suite.
Native Var.data is a NumPy storage read, so it must reject meta tensors.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import unittest

import numpy as np
import jittor as jt


@contextmanager
def meta_construction(enabled=True):
    previous = jt.core._set_meta_construction(enabled)
    try:
        yield
    finally:
        jt.core._set_meta_construction(previous)


class TestNativeMetaTensor(unittest.TestCase):
    def setUp(self):
        self.previous_meta = jt.core._set_meta_construction(False)
        self.flags = jt.flag_scope(use_cuda=0, lazy_execution=1)
        self.flags.__enter__()

    def tearDown(self):
        jt.core._set_meta_construction(False)
        try:
            self.flags.__exit__(None, None, None)
        finally:
            jt.core._set_meta_construction(self.previous_meta)

    def assert_meta(self, value, shape, dtype="float32"):
        self.assertIsInstance(value, jt.Var)
        self.assertTrue(value._is_meta)
        self.assertEqual(tuple(value.shape), tuple(shape))
        self.assertEqual(str(value.dtype), dtype)
        self.assertEqual(value.location(), "meta")
        self.assertEqual(value._mem_ptr_now, 0)
        self.assertEqual(value._storage_address, 0)

    def test_factory_has_native_readonly_state_and_no_storage(self):
        for shape in ((), (0,), (2, 3)):
            with self.subTest(shape=shape):
                value = jt.core.meta_empty(shape, "float64")
                self.assert_meta(value, shape, "float64")
                with self.assertRaises((AttributeError, TypeError)):
                    value._is_meta = False
        with self.assertRaisesRegex(RuntimeError, "non-negative"):
            jt.core.meta_empty((-1, 2), "float32")

    def test_shape_inference_views_and_detach(self):
        value = jt.core.meta_empty((2, 3), "float32")
        self.assert_meta(value + 2.0, (2, 3))
        self.assert_meta(value.sum(1), (2,))
        reshaped = value.reshape((3, 2))
        self.assert_meta(reshaped, (3, 2))
        self.assertEqual(tuple(reshaped._storage_strides()), (2, 1))
        self.assert_meta(value.transpose(1, 0), (3, 2))
        self.assert_meta(value[1:], (1, 3))
        detached = value.detach()
        self.assert_meta(detached, (2, 3))
        # Native detach stops its producer edge; unlike Torch detach, the
        # fresh output keeps native Var trainability. Compare a real native
        # counterpart while independently requiring storage-free metadata.
        real_detached = jt.empty((2, 3)).detach()
        self.assertEqual(detached.is_stop_grad(), real_detached.is_stop_grad())
        self.assertTrue(detached.is_backward_leaf)
        self.assert_meta(value.cast("float64"), (2, 3), "float64")

    def test_data_reads_and_real_migration_reject_without_allocating(self):
        value = jt.core.meta_empty((1,), "float32")
        callbacks = []
        reads = {
            "native_data": lambda: value.data,
            "numpy": value.numpy,
            "fetch_sync": value.fetch_sync,
            "item": value.item,
            "sync": value.sync,
            "raw_ptr": lambda: value.raw_ptr,
            "device_ptr": lambda: value.device_raw_ptr,
            "migrate_cpu": value.migrate_to_cpu,
            "copy_cpu": value._copy_to_cpu,
            "fetch_callback": lambda: value.fetch(lambda result: callbacks.append(result)),
        }
        for name, read in reads.items():
            with self.subTest(boundary=name):
                with self.assertRaisesRegex(RuntimeError, "meta"):
                    read()
                self.assert_meta(value, (1,))
        self.assertEqual(callbacks, [])
        empty = jt.core.meta_empty((0,), "float32")
        with self.assertRaisesRegex(RuntimeError, "meta"):
            empty.numpy()

    def test_sync_all_and_weak_sync_ignore_live_meta_consumers(self):
        scalar = jt.array(3.0)
        metadata = jt.core.meta_empty((4,), "float32")
        mixed = metadata + scalar
        real = scalar + 2.0
        jt.sync_all()
        np.testing.assert_array_equal(real.numpy(), np.array(5.0, dtype=np.float32))
        self.assert_meta(metadata, (4,))
        self.assert_meta(mixed, (4,))
        with self.assertRaisesRegex(RuntimeError, "meta"):
            mixed.sync()

    def test_eager_scope_factories_remain_meta_and_do_not_consume_rng(self):
        jt.set_seed(731)
        expected = jt.rand((8,)).numpy()
        jt.set_seed(731)
        with jt.flag_scope(lazy_execution=0):
            with meta_construction():
                values = (jt.empty((2, 3)), jt.rand((2, 3)), jt.ones((2, 3)))
                for value in values:
                    self.assert_meta(value, (2, 3))
                self.assert_meta(values[1] * 2.0 + 1.0, (2, 3))
            actual = jt.rand((8,)).numpy()
        np.testing.assert_array_equal(actual, expected)

    def test_nested_scope_restores_after_exception_and_cpu_override(self):
        with meta_construction():
            self.assert_meta(jt.empty((2,)), (2,))
            with meta_construction(False):
                real = jt.empty((2,))
                self.assertFalse(real._is_meta)
            self.assert_meta(jt.empty((2,)), (2,))
            with self.assertRaisesRegex(ValueError, "scope exit"):
                with meta_construction(False):
                    raise ValueError("scope exit")
            self.assert_meta(jt.empty((2,)), (2,))
        self.assertFalse(jt.empty((2,))._is_meta)

    def test_scope_is_thread_local(self):
        def other_thread():
            initial = jt.core._set_meta_construction(False)
            try:
                real = jt.empty((2,))
                with meta_construction():
                    metadata = jt.empty((2,))
                restored = jt.empty((2,))
                return initial, real._is_meta, metadata._is_meta, restored._is_meta
            finally:
                jt.core._set_meta_construction(initial)

        with meta_construction():
            with ThreadPoolExecutor(max_workers=1) as executor:
                result = executor.submit(other_thread).result(timeout=30)
            self.assertEqual(result, (False, False, True, False))
            self.assert_meta(jt.empty((2,)), (2,))

    def test_array_construction_and_numpy_reuse_attach_no_storage(self):
        source = np.arange(12, dtype=np.float32).reshape(3, 4)
        real = jt.array(source)
        with meta_construction():
            values = (jt.array(source), jt.array(source[:, ::2]),
                      jt.reuse_np_array(source), jt.core.ops.array(real))
            for value, shape in zip(values, ((3, 4), (3, 2), (3, 4), (3, 4))):
                self.assert_meta(value, shape)
            with jt.flag_scope(auto_convert_64_to_32=1):
                narrowed = jt.array(np.arange(12, dtype=np.float64))
                self.assert_meta(narrowed, (12,), "float32")
        self.assertFalse(real._is_meta)
        np.testing.assert_array_equal(real.numpy(), source)

    def test_meta_assignment_preserves_state_and_increments_version(self):
        destination = jt.core.meta_empty((2, 3), "float32").stop_grad()
        source = jt.ones((2, 3)).stop_grad()
        alias = destination.detach()
        before = destination._autograd_version()
        destination.assign(source)
        self.assert_meta(destination, (2, 3))
        self.assertEqual(destination._autograd_version(), before + 1)
        self.assertEqual(alias._autograd_version(), before + 1)
        before = destination._autograd_version()
        destination._copy_into(source)
        self.assert_meta(destination, (2, 3))
        self.assertEqual(destination._autograd_version(), before + 1)
        with self.assertRaisesRegex(RuntimeError, "matching shapes"):
            destination.assign(jt.ones((6,)).stop_grad())
        with self.assertRaisesRegex(RuntimeError, "meta"):
            source.assign(destination)
        with self.assertRaisesRegex(RuntimeError, "meta"):
            source._copy_into(destination)
        self.assertFalse(source._is_meta)
        np.testing.assert_array_equal(source.numpy(), np.ones((2, 3), dtype=np.float32))

    def test_detached_meta_rebind_does_not_write_through_previous_storage(self):
        original = jt.ones((2, 3)).stop_grad()
        alias = original.detach()
        version = alias._autograd_version()
        metadata = jt.core.meta_empty((2, 3), "float32").stop_grad()
        original._rebind_detached(metadata)
        self.assert_meta(original, (2, 3))
        self.assertTrue(original.is_stop_grad())
        self.assertFalse(alias._is_meta)
        self.assertEqual(alias._autograd_version(), version)
        np.testing.assert_array_equal(alias.numpy(), np.ones((2, 3), dtype=np.float32))
        with self.assertRaisesRegex(RuntimeError, "meta"):
            alias.assign(original)
        original._rebind_detached(jt.zeros((2, 3)).stop_grad())
        self.assert_meta(metadata, (2, 3))
        self.assertFalse(original._is_meta)
        np.testing.assert_array_equal(original.numpy(), np.zeros((2, 3), dtype=np.float32))
        np.testing.assert_array_equal(alias.numpy(), np.ones((2, 3), dtype=np.float32))

    def test_upstream_physical_and_async_storage_boundaries_reject_meta(self):
        metadata = jt.core.meta_empty((2,), "float32").stop_grad()
        real = jt.empty((2,)).stop_grad()
        boundaries = {
            "async_meta_destination": lambda: jt.core._copy_into_async(metadata, real),
            "async_meta_source": lambda: jt.core._copy_into_async(real, metadata),
            "async_wait": lambda: jt.core._copy_wait(metadata),
            "physical_window": metadata._physical_storage_window,
            "validate_meta_destination": lambda: metadata._validate_copy_from(real),
            "validate_meta_source": lambda: real._validate_copy_from(metadata),
        }
        for name, call in boundaries.items():
            with self.subTest(boundary=name):
                with self.assertRaisesRegex(RuntimeError, "meta"):
                    call()
                self.assert_meta(metadata, (2,))
                self.assertEqual(real._mem_ptr_now, 0)
        boolean = jt.core.meta_empty((2,), "bool")
        self.assertFalse(boolean._try_fill_bool_cuda(True))
        self.assert_meta(boolean, (2,), "bool")

    def test_data_dependent_shape_is_rejected(self):
        condition = jt.core.meta_empty((4,), "bool")
        with self.assertRaisesRegex(RuntimeError, "data-dependent.*shape"):
            jt.where(condition)
        self.assert_meta(condition, (4,), "bool")



    def test_meta_empty_and_inferred_shape_overflow_rejected(self):
        for shape in ((2**32, 2**32), (2**21, 2**21, 2**21), (2**62, 2), (0, 2**32, 2**32)):
            with self.subTest(shape=shape):
                with self.assertRaises(RuntimeError):
                    jt.core.meta_empty(shape, "float32")
        big_1d = jt.core.meta_empty((2**32,), "float32")
        with self.assertRaises(RuntimeError):
            big_1d.broadcast((2**32, 2**32))
        strided = jt.core.meta_empty((3, 2), "float32", (1, 3))
        self.assert_meta(strided, (3, 2), "float32")
        self.assertEqual(tuple(strided._storage_strides()), (1, 3))
        self.assertTrue(strided.is_backward_leaf)

    def test_meta_mixed_with_real_rejected_on_cpu_and_cuda(self):
        modes = (0, 1) if jt.has_cuda else (0,)
        for use_cuda in modes:
            with jt.flag_scope(use_cuda=use_cuda):
                meta = jt.core.meta_empty((2, 3), "float32")
                real = jt.ones((2, 3), dtype="float32")
                rhs_real = jt.ones((3, 4), dtype="float32")
                cases = {
                    "add": lambda: meta + real,
                    "radd": lambda: real + meta,
                    "eq": lambda: meta == real,
                    "ternary": lambda: jt.ternary(meta > 0, real, meta),
                    "concat": lambda: jt.concat([meta, real], dim=0),
                    "stack": lambda: jt.stack([meta, real], dim=0),
                    "matmul": lambda: jt.matmul(meta, rhs_real),
                }
                for name, call in cases.items():
                    with self.subTest(use_cuda=use_cuda, op=name):
                        with self.assertRaisesRegex(RuntimeError, "expected device meta"):
                            call()

    def test_meta_to_preserves_autograd_and_honors_no_grad(self):
        source = jt.ones((2, 3), dtype="float32").start_grad()
        converted = jt.core.meta_to(source, "float32", (1, 3))
        self.assert_meta(converted, (2, 3), "float32")
        self.assertEqual(tuple(converted._storage_strides()), (1, 3))
        self.assertFalse(converted.is_backward_leaf)
        self.assertNotEqual(int(converted.grad_fn_node_id), -1)
        self.assertTrue(converted.requires_grad)

        with jt.no_grad():
            detached = jt.core.meta_to(source, "float32", (1, 3))
        self.assert_meta(detached, (2, 3), "float32")
        self.assertEqual(tuple(detached._storage_strides()), (1, 3))
        self.assertTrue(detached.is_backward_leaf)
        self.assertEqual(int(detached.grad_fn_node_id), -1)
        self.assertFalse(detached.requires_grad)

        integral = jt.core.meta_to(source, "int64")
        self.assert_meta(integral, (2, 3), "int64")
        self.assertTrue(integral.is_backward_leaf)
        self.assertEqual(int(integral.grad_fn_node_id), -1)
        self.assertFalse(integral.requires_grad)


    def test_meta_concat_stack_and_grad_on_cpu_and_cuda(self):
        modes = (0, 1) if jt.has_cuda else (0,)
        for use_cuda in modes:
            with jt.flag_scope(use_cuda=use_cuda):
                m = jt.core.meta_empty((2, 3), "float32")
                n = jt.core.meta_empty((4, 3), "float32")
                c2 = jt.concat([m, n], dim=0)
                self.assert_meta(c2, (6, 3), "float32")
                c33 = jt.concat([m] * 33, dim=0)
                self.assert_meta(c33, (66, 3), "float32")
                s2 = jt.stack([m, m], dim=0)
                self.assert_meta(s2, (2, 2, 3), "float32")

                x = jt.core.meta_empty((), "float32").start_grad()
                gx = jt.grad(x, x)
                self.assert_meta(gx, (), "float32")

                w = jt.core.meta_empty((2, 3), "float32").start_grad()
                loss = jt.core.meta_to(w, "float64").sum()
                gw = jt.grad(loss, w)
                self.assert_meta(gw, (2, 3), "float32")

                empty_mid = jt.core.meta_empty((2, 0, 3), "float32")
                self.assertEqual(tuple(empty_mid._storage_strides()), (3, 3, 1))


    def test_meta_slice_partition_cat_setitem_and_empty_stride_overflow(self):
        modes = (0, 1) if jt.has_cuda else (0,)
        for use_cuda in modes:
            with jt.flag_scope(use_cuda=use_cuda):
                # Axis-0 and axis-1 slice-partition backward on meta
                x = jt.core.meta_empty((2, 4), "float32").start_grad()
                g_ax0 = jt.grad((x[:1, :] + x[1:, :]).sum(), x)
                self.assert_meta(g_ax0, (2, 4), "float32")
                g_ax1 = jt.grad((x[:, :2] + x[:, 2:]).sum(), x)
                self.assert_meta(g_ax1, (2, 4), "float32")

                # Backward through homogeneous meta concat/stack (2 and 33 inputs)
                g_cat2 = jt.grad(jt.concat([x, x], dim=0).sum(), x)
                self.assert_meta(g_cat2, (2, 4), "float32")
                g_cat33 = jt.grad(jt.concat([x] * 33, dim=0).sum(), x)
                self.assert_meta(g_cat33, (2, 4), "float32")
                g_stack = jt.grad(jt.stack([x, x], dim=0).sum(), x)
                self.assert_meta(g_stack, (2, 4), "float32")

                # SetitemOp index vs value classification
                cpu_idx = jt.array([0, 1], dtype="int64")
                meta_idx = jt.core.meta_empty((2,), "int64")
                m_dst = jt.core.meta_empty((4, 3), "float32")
                m_val = jt.core.meta_empty((2, 3), "float32")
                r_val = jt.ones((2, 3), dtype="float32")
                res1 = m_dst.setitem(cpu_idx, m_val)
                self.assert_meta(res1, (4, 3), "float32")
                res2 = m_dst.setitem(meta_idx, m_val)
                self.assert_meta(res2, (4, 3), "float32")
                with self.assertRaisesRegex(RuntimeError, "expected device meta"):
                    m_dst.setitem(meta_idx, r_val)
                g_idx = jt.grad(x[jt.array([0], dtype="int64")].sum(), x)
                self.assert_meta(g_idx, (2, 4), "float32")

        # Empty-dim inferred dense stride overflow rejected while strided view succeeds
        empty_base = jt.core.meta_empty((1, 2**32, 0, 1), "float32")
        expanded = jt.core.meta_strided_view(
            empty_base, (1, 2**32, 0, 2**32), (0, 1, 1, 0), 0
        )
        self.assert_meta(expanded, (1, 2**32, 0, 2**32), "float32")
        with self.assertRaisesRegex(RuntimeError, "overflow"):
            _ = expanded + 1


if __name__ == "__main__":
    unittest.main()
