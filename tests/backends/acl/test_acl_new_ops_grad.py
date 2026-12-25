"""Reference gradient tests for native ACL backward operators."""
import unittest
import numpy as np
import jittor as jt


def _require_acl():
    if not getattr(jt.compiler, "has_acl", False):
        raise unittest.SkipTest("ACL backend not built")


class TestACLNewOpsGrad(unittest.TestCase):
    def test_index_select_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4))
            idx = jt.array(np.array([2, 0, 2], dtype=np.int64))
            y = jt.misc.index_select(x, 0, idx)
            g = jt.grad((y * jt.arange(12, dtype="float32").reshape(3, 4)).sum(), x).numpy()
            self.assertEqual(g.shape, (3, 4))
            self.assertTrue(np.isfinite(g).all())

    def test_index_add_grad(self):
        _require_acl()
        from jittor.backends.acl.kernels.ops.gather_scatter_op import IndexAddACL
        with jt.flag_scope(use_cuda=1):
            dst = jt.zeros((4, 3), dtype="float32")
            src = jt.ones((2, 3), dtype="float32")
            idx = jt.array(np.array([1, 3], dtype=np.int32))
            y = IndexAddACL()(dst, 0, idx, src)
            gd, gs = jt.grad(y.sum(), [dst, src])
            self.assertTrue(np.allclose(gd.numpy(), np.ones((4, 3), dtype=np.float32)))
            self.assertTrue(np.allclose(gs.numpy(), np.ones((2, 3), dtype=np.float32)))

    def test_constant_pad_nd_grad(self):
        _require_acl()
        from jittor.backends.acl.kernels.ops.getitem_op import ConstantPadNdACL
        with jt.flag_scope(use_cuda=1):
            x = jt.ones((2, 4), dtype="float32")
            y = ConstantPadNdACL()(x, (1, 2, 0, 1), 0.0)
            gx = jt.grad(y.sum(), x).numpy()
            self.assertTrue(np.allclose(gx, np.ones((2, 4), dtype=np.float32)))

    def test_constant_pad_mixed_grad(self):
        _require_acl()
        from jittor.backends.acl.kernels.ops.getitem_op import ConstantPadNdACL

        class HalfGrad(jt.Function):
            def execute(self, x):
                return x.clone()

            def grad(self, dy):
                return dy.cast("float16")

        with jt.flag_scope(use_cuda=1):
            x = jt.ones((1, 16, 779), dtype="float32")
            y = ConstantPadNdACL()(x, (0, 53), 0.0)
            weights = np.arange(832, dtype=np.float32) % 23 - 11
            dy = np.broadcast_to(weights, (1, 16, 832)).copy()
            dx = jt.grad((HalfGrad()(y) * jt.array(dy)).sum(), x).numpy()
            self.assertEqual(dx.dtype, np.float32)
            np.testing.assert_array_equal(dx, dy[:, :, :779])

    def test_nan_to_num_grad(self):
        _require_acl()
        from jittor.backends.acl.kernels.ops.nantonum_op import nan_to_num_acl
        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.array([1.0, float("nan"), -2.0, float("inf")], dtype=np.float32))
            y = nan_to_num_acl(x, 0.0, 5.0, -5.0)
            gx = jt.grad(y.sum(), x).numpy()
            self.assertTrue(np.allclose(gx, np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)))

    def test_swiglu_grad(self):
        _require_acl()
        from jittor.backends.acl.kernels.ops.silu_op import SwiGluACL
        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.linspace(-1.0, 1.0, 16, dtype=np.float32).reshape(2, 8))
            y = SwiGluACL()(x, -1)
            gx = jt.grad(y.sum(), x).numpy()
            self.assertEqual(gx.shape, (2, 8))
            self.assertTrue(np.isfinite(gx).all())

    def test_log_softmax_grad(self):
        _require_acl()
        from jittor.backends.acl.kernels.ops.softmax_op import LogSoftmaxACL
        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4))
            y = LogSoftmaxACL()(x, -1)
            gx = jt.grad((y * jt.arange(12, dtype="float32").reshape(3, 4)).sum(), x).numpy()
            self.assertEqual(gx.shape, (3, 4))
            self.assertTrue(np.isfinite(gx).all())


if __name__ == "__main__":
    unittest.main()
