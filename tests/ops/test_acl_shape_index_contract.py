"""Source draft for ACL shape-index execution and strided-view backward."""
import unittest

import numpy as np
import jittor as jt
from _helpers import capability as _test_capability
from jittor._runtime.fallback import forbid_backend_fallbacks


@unittest.skipIf(
    not _test_capability.check_accelerator("acl", backend=jt).enabled,
    "No ACL device available",
)
class TestAclShapeIndexContract(unittest.TestCase):
    def _index_expected(self, shape, dim):
        shape = tuple(shape)
        axis = [1] * len(shape)
        axis[dim] = shape[dim]
        values = np.arange(shape[dim], dtype=np.int64).reshape(axis)
        return np.broadcast_to(values, shape).copy()

    def test_single_output_int64_index_axes_and_boundaries(self):
        cases = (
            ((2, 3, 4), 0),
            ((2, 3, 4), 1),
            ((2, 3, 4), 2),
            ((1, 3), 0),
            ((1, 3), 1),
            ((2, 0, 3), 0),
            ((2, 0, 3), 1),
            ((2, 0, 3), 2),
        )
        with jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
            for shape, dim in cases:
                with self.subTest(shape=shape, dim=dim):
                    before = jt.core.backend_fallback_count()
                    actual = jt.index(shape, dim, dtype="int64")
                    jt.sync([actual])
                    self.assertEqual(tuple(actual.shape), shape)
                    self.assertEqual(str(actual.dtype), "int64")
                    self.assertEqual(jt.core.dispatch_context([actual])[0], "acl")
                    np.testing.assert_array_equal(actual.numpy(), self._index_expected(shape, dim))
                    self.assertEqual(jt.core.backend_fallback_count(), before)

    def test_unproven_additive_setitem_stays_rejected(self):
        with jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error"):
            base = jt.array(np.array([10, 20, 30, 40], dtype=np.float32))
            indices = jt.array(np.array([1, 1, 3], dtype=np.int64))
            values = jt.array(np.array([1, 2, 4], dtype=np.float32))
            before = jt.core.backend_fallback_count()
            updated = base.setitem(indices, values, "add")
            with self.assertRaisesRegex(
                RuntimeError,
                r"Backend fallback: op=setitem.*advanced or invalid setitem arity",
            ):
                jt.sync([updated])
            self.assertGreater(jt.core.backend_fallback_count(), before)

    def test_empty_strided_view_gradient_does_not_enter_scatter(self):
        with jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
            base = jt.array(np.empty((0,), dtype=np.float32))
            view = base._strided_view((0,), (1,), 0)
            grad = jt.grad(view.sum(), base)
            jt.sync([grad])
            self.assertEqual(tuple(grad.shape), (0,))
            np.testing.assert_array_equal(grad.numpy(), np.empty((0,), dtype=np.float32))

    def test_singleton_strided_gradient_uses_acl_scatter(self):
        with jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
            base = jt.array(np.array([5], dtype=np.float32))
            view = base._strided_view((1,), (1,), 0)
            weights = jt.array(np.array([7], dtype=np.float32))
            before = jt.core.backend_fallback_count()
            grad = jt.grad((view * weights).sum(), base)
            jt.sync([grad])
            np.testing.assert_array_equal(grad.numpy(), np.array([7], dtype=np.float32))
            self.assertEqual(jt.core.backend_fallback_count(), before)

    def test_nonzero_base_storage_offset_is_not_scatter_eligible(self):
        with jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error"):
            parent = jt.array(np.arange(8, dtype=np.float32))
            base = parent._strided_view((6,), (1,), 1)
            view = base._strided_view((2, 2), (1, 2), 0)
            weights = jt.array(np.array([[1, 2], [3, 4]], dtype=np.float32))
            before = jt.core.backend_fallback_count()
            grad = jt.grad((view * weights).sum(), base)
            with self.assertRaisesRegex(
                RuntimeError,
                r"Backend fallback: op=setitem.*advanced or invalid setitem arity",
            ):
                jt.sync([grad])
            self.assertGreater(jt.core.backend_fallback_count(), before)

    def test_half_precision_strided_gradient_accumulates_in_float32(self):
        cases = (
            ((1, 2), 0, np.array([[1, 3, 2], [4, 0, 0]], dtype=np.float32)),
            ((1, 1), 1, np.array([[0, 1, 5], [4, 0, 0]], dtype=np.float32)),
        )
        for dtype in ("float16", "bfloat16"):
            for strides, offset, expected in cases:
                with self.subTest(dtype=dtype, strides=strides, offset=offset):
                    with jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
                        base = jt.array(np.arange(6, dtype=np.float32).reshape(2, 3)).cast(dtype)
                        view = base._strided_view((2, 2), strides, offset)
                        weights = jt.array(np.array([[1, 2], [3, 4]], dtype=np.float32)).cast(dtype)
                        before = jt.core.backend_fallback_count()
                        grad = jt.grad((view * weights).sum(), base)
                        jt.sync([grad])
                        self.assertEqual(str(grad.dtype), dtype)
                        self.assertEqual(jt.core.dispatch_context([grad])[0], "acl")
                        np.testing.assert_array_equal(grad.cast("float32").numpy(), expected)
                        self.assertEqual(jt.core.backend_fallback_count(), before)

    def test_strided_view_backward_uses_acl_shape_index(self):
        cases = (
            ((1, 2), 0, np.array([[1, 3, 2], [4, 0, 0]], dtype=np.float32)),
            ((1, 1), 0, np.array([[1, 5, 4], [0, 0, 0]], dtype=np.float32)),
        )
        with jt.flag_scope(use_acl=1, use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
            for strides, offset, expected in cases:
                with self.subTest(strides=strides, offset=offset):
                    base = jt.array(np.arange(6, dtype=np.float32).reshape(2, 3))
                    view = base._strided_view((2, 2), strides, offset)
                    weights = jt.array(np.array([[1, 2], [3, 4]], dtype=np.float32))
                    before = jt.core.backend_fallback_count()
                    grad = jt.grad((view * weights).sum(), base)
                    jt.sync([grad])
                    self.assertEqual(jt.core.dispatch_context([grad])[0], "acl")
                    np.testing.assert_array_equal(grad.numpy(), expected)
                    self.assertEqual(jt.core.backend_fallback_count(), before)



if __name__ == "__main__":
    unittest.main()
