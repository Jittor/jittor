"""Native storage-free strided aliases; run independently of Torch mode."""
import gc
import unittest
import jittor as jt


class TestMetaStridedView(unittest.TestCase):
    def assert_layout(self, value, shape, strides, offset, dtype="float32"):
        self.assertTrue(value._is_meta)
        self.assertEqual(tuple(value.shape), shape)
        self.assertEqual(tuple(value._storage_strides()), strides)
        self.assertEqual(value._storage_offset(), offset)
        self.assertEqual(str(value.dtype), dtype)
        self.assertEqual(value.location(), "meta")
        self.assertEqual(value._mem_ptr_now, 0)
        self.assertEqual(value._storage_address, 0)

    def test_padded_permuted_and_broadcast_layouts(self):
        root = jt.core.meta_empty((24,), "float64")
        for shape, strides, offset in [((3, 4), (8, 1), 2),
                                        ((4, 3), (1, 8), 2),
                                        ((7, 3), (0, 1), 4)]:
            with self.subTest(shape=shape, strides=strides):
                view = jt.core.meta_strided_view(root, shape, strides, offset)
                self.assert_layout(view, shape, strides, offset, "float64")
                self.assertEqual(view._saved_storage_version()[1],
                                 root._saved_storage_version()[1])
        self.assert_layout(root, (24,), (1,), 0, "float64")

    def test_relative_offset_and_base_span(self):
        root = jt.core.meta_empty((32,), "float32")
        parent = jt.core.meta_strided_view(root, (3, 4), (8, 1), 2)
        child = jt.core.meta_strided_view(parent, (2, 2), (8, 1), 3)
        self.assert_layout(child, (2, 2), (8, 1), 5)
        # The root has spare capacity, but the named base's span is 20.
        with self.assertRaisesRegex(RuntimeError, "storage span"):
            jt.core.meta_strided_view(parent, (2,), (1,), 19)

    def test_scalar_empty_and_exact_boundary(self):
        root = jt.core.meta_empty((8,), "int64")
        self.assert_layout(jt.core.meta_strided_view(root, (), (), 7),
                           (), (), 7, "int64")
        self.assert_layout(jt.core.meta_strided_view(root, (2,), (3,), 4),
                           (2,), (3,), 4, "int64")
        self.assert_layout(jt.core.meta_strided_view(root, (0, 3), (5, 1), 8),
                           (0, 3), (5, 1), 8, "int64")
        empty = jt.core.meta_empty((0,), "float32")
        self.assert_layout(jt.core.meta_strided_view(empty, (0,), (1,)),
                           (0,), (1,), 0)

    def test_source_lifetime_and_no_execution(self):
        with jt.flag_scope(lazy_execution=0):
            root = jt.core.meta_empty((32,), "float32")
            view = jt.core.meta_strided_view(root, (3, 4), (8, 1), 2)
            identity = root._saved_storage_version()[1]
            del root
            gc.collect()
            for _ in range(20):
                jt.core.meta_empty((32,), "float32")
            detached = view.detach()
            self.assert_layout(detached, (3, 4), (8, 1), 2)
            self.assertEqual(detached._saved_storage_version()[1], identity)
            for result in (view.transpose(1, 0), view[1:], view + 1):
                self.assertTrue(result._is_meta)
                self.assertEqual(result._mem_ptr_now, 0)
            jt.sync_all()
            self.assert_layout(view, (3, 4), (8, 1), 2)

    def test_shared_versions_without_materializing(self):
        root = jt.core.meta_empty((16,), "float32").stop_grad()
        view = jt.core.meta_strided_view(root, (2, 3), (5, 1), 1).stop_grad()
        sibling = jt.core.meta_strided_view(root, (2, 3), (5, 1), 2).stop_grad()
        before = root._autograd_version()
        view._copy_into(jt.core.meta_empty((2, 3), "float32"))
        for value in (root, view, sibling):
            self.assertEqual(value._autograd_version(), before + 1)
            self.assertEqual(value._storage_address, 0)
        self.assertEqual(view._saved_storage_version()[1:], root._saved_storage_version()[1:])

    def test_data_boundaries_remain_closed(self):
        view = jt.core.meta_strided_view(jt.core.meta_empty((24,), "float32"),
                                        (3, 4), (8, 1), 2)
        for read in (view.numpy, view.item, view.sync, view._copy_to_cpu,
                     view._physical_storage_window, lambda: view.data):
            with self.subTest(read=read):
                with self.assertRaisesRegex(RuntimeError, "meta"):
                    read()
                self.assertEqual(view._storage_address, 0)

    def test_invalid_layouts_and_real_base_reject(self):
        base = jt.core.meta_empty((16,), "float32")
        invalid = [((2, 3), (1,), 0, "rank"),
                   ((-1,), (1,), 0, "non-negative"),
                   ((2,), (-1,), 0, "non-negative"),
                   ((2,), (1,), -1, "non-negative"),
                   ((2, 3), (8, 1), 6, "storage span"),
                   ((0,), (1,), 17, "storage span"),
                   ((3,), (2**62,), 0, "overflow"),
                   ((1,), (2**62,), 0, "overflow"),
                   ((1,), (2**61,), 0, "overflow"),
                   ((2**32, 2**32), (1, 1), 0, "overflow")]
        for shape, strides, offset, message in invalid:
            with self.subTest(shape=shape, strides=strides, offset=offset):
                with self.assertRaisesRegex(RuntimeError, message):
                    jt.core.meta_strided_view(base, shape, strides, offset)
        real = jt.empty((16,))
        with self.assertRaisesRegex(RuntimeError, "metadata-only base"):
            jt.core.meta_strided_view(real, (2,), (1,))
        self.assertFalse(real._is_meta)
        self.assert_layout(base, (16,), (1,), 0)


if __name__ == "__main__":
    unittest.main()
