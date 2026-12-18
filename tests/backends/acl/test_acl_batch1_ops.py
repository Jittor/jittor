"""Forward and backward numerical reference tests for Batch 1 native ACL ops."""
import unittest
import numpy as np
import jittor as jt


def _require_acl():
    if not getattr(jt.compiler, "has_acl", False):
        raise unittest.SkipTest("ACL backend not built")


class TestACLBatch1Ops(unittest.TestCase):
    def test_conv_transpose2d_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((2, 4, 6, 6), dtype="float32")
            w = jt.randn((4, 3, 3, 3), dtype="float32")
            b = jt.randn((3,), dtype="float32")
            y = jt.nn.conv_transpose2d(x, w, b, stride=2, padding=1, output_padding=1)
            gx, gw, gb = jt.grad(y.sum(), [x, w, b])
            self.assertEqual(tuple(y.shape), (2, 3, 12, 12))
            for g in (gx, gw, gb):
                self.assertTrue(np.isfinite(g.numpy()).all())

    def test_avg_pool3d_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((2, 4, 6, 6, 6), dtype="float32")
            y = jt.nn.avg_pool3d(x, 2, stride=2)
            gx = jt.grad(y.sum(), x).numpy()
            self.assertEqual(tuple(y.shape), (2, 4, 3, 3, 3))
            self.assertTrue(np.allclose(gx, np.full_like(gx, 0.125), atol=1e-5))

    def test_max_pool3d_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((2, 4, 6, 6, 6), dtype="float32")
            y = jt.nn.max_pool3d(x, 2, stride=2)
            gx = jt.grad(y.sum(), x).numpy()
            self.assertEqual(tuple(y.shape), (2, 4, 3, 3, 3))
            self.assertAlmostEqual(float(gx.sum()), float(y.numel()), places=3)

    def test_upsample_bilinear2d_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((2, 4, 4, 4), dtype="float32")
            y = jt.nn.interpolate(x, size=(8, 8), mode="bilinear", align_corners=False)
            gx = jt.grad(y.sum(), x).numpy()
            self.assertEqual(tuple(y.shape), (2, 4, 8, 8))
            self.assertTrue(np.isfinite(gx).all())

    def test_grid_sample_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((2, 4, 6, 6), dtype="float32")
            g = jt.rand((2, 4, 4, 2), dtype="float32") * 2.0 - 1.0
            y = jt.nn.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)
            gx, gg = jt.grad(y.sum(), [x, g])
            self.assertTrue(np.isfinite(gx.numpy()).all())
            self.assertTrue(np.isfinite(gg.numpy()).all())

    def test_spatial_pad_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((2, 4, 6, 6), dtype="float32")
            for mode in ("reflect", "replicate", "circular"):
                y = jt.nn.pad(x, (1, 2, 1, 2), mode=mode)
                gx = jt.grad(y.sum(), x).numpy()
                self.assertEqual(tuple(y.shape), (2, 4, 9, 9))
                self.assertAlmostEqual(float(gx.sum()), float(y.numel()), places=3)

    def test_kthvalue_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.array([[3.0, 1.0, 4.0, 2.0], [8.0, 6.0, 5.0, 7.0]], dtype=np.float32))
            vals, idx = jt.kthvalue(x, 2, dim=-1)
            self.assertTrue(np.allclose(vals.numpy(), [2.0, 6.0]))
            gx = jt.grad(vals.sum(), x).numpy()
            self.assertTrue(np.allclose(gx, [[0, 0, 0, 1], [0, 1, 0, 0]]))

    def test_median_dim_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.array([[3.0, 1.0, 4.0, 2.0], [8.0, 6.0, 5.0, 7.0]], dtype=np.float32))
            vals = jt.median(x, dim=-1)
            self.assertTrue(np.allclose(vals.numpy(), [2.0, 6.0]))
            gx = jt.grad(vals.sum(), x).numpy()
            self.assertTrue(np.allclose(gx, [[0, 0, 0, 1], [0, 1, 0, 0]]))

    def test_tril_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.ones((4, 4), dtype="float32")
            y = jt.tril(x, diagonal=0)
            gx = jt.grad(y.sum(), x).numpy()
            self.assertTrue(np.allclose(gx, np.tril(np.ones((4, 4), dtype=np.float32))))

    def test_diag_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            v = jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32))
            m = jt.diag(v, diagonal=1)
            gv = jt.grad(m.sum(), v).numpy()
            self.assertTrue(np.allclose(gv, np.ones(3, dtype=np.float32)))
            d = jt.diag(m, diagonal=1)
            gm = jt.grad(d.sum(), m).numpy()
            self.assertTrue(np.allclose(gm, np.diag(np.ones(3, dtype=np.float32), k=1)))

    def test_cummin_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            x = jt.array(np.array([4.0, 2.0, 3.0, 1.0], dtype=np.float32))
            vals, idx = jt.cummin(x, dim=0)
            self.assertTrue(np.allclose(vals.numpy(), [4.0, 2.0, 2.0, 1.0]))
            gx = jt.grad(vals.sum(), x).numpy()
            self.assertTrue(np.allclose(gx, [1.0, 2.0, 0.0, 1.0]))

    def test_atan2_grad(self):
        _require_acl()
        with jt.flag_scope(use_cuda=1):
            y = jt.array(np.array([1.0, -1.0, 2.0, 0.5], dtype=np.float32))
            x = jt.array(np.array([1.0, 2.0, 1.0, 1.5], dtype=np.float32))
            out = jt.atan2(y, x)
            self.assertTrue(np.allclose(out.numpy(), np.arctan2(y.numpy(), x.numpy()), atol=1e-5))
            gy, gx = jt.grad(out.sum(), [y, x])
            denom = x.numpy() ** 2 + y.numpy() ** 2
            self.assertTrue(np.allclose(gy.numpy(), x.numpy() / denom, atol=1e-5))
            self.assertTrue(np.allclose(gx.numpy(), -y.numpy() / denom, atol=1e-5))
