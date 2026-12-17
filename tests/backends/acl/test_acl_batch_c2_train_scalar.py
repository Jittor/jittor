"""Native Jittor parity & regression tests for Batch C2 ACL training & scalar folding."""

import unittest

import numpy as np
import pytest
import jittor as jt
from jittor import nn
from jittor.backends.acl.kernels._soc import supports_bfloat16

pytestmark = pytest.mark.npu


@unittest.skipUnless(getattr(jt.compiler, "has_acl", False), "ACL backend required")
class TestAclBatchC2TrainScalarNative(unittest.TestCase):
    def setUp(self):
        self._saved_use_cuda = jt.flags.use_cuda
        self._saved_hf32 = getattr(jt.flags, "acl_allow_hf32", 0)

    def tearDown(self):
        from jittor.backends.acl.kernels import normalization as _acl_norm
        from jittor.backends.acl.kernels.ops import setitem_op as _acl_setitem
        _acl_norm._BN_DUMMY_STATS_CACHE.clear()
        _acl_norm._AFFINE_UNIT_CACHE.clear()
        _acl_setitem._SINGLE_AXIS_NORM_CACHE.clear()
        jt.flags.use_cuda = self._saved_use_cuda
        if hasattr(jt.flags, "acl_allow_hf32"):
            jt.flags.acl_allow_hf32 = self._saved_hf32
        jt.gc()

    def test_c2_2_batchnorm_training_running_stats_multistep_and_eval(self):
        rng = np.random.default_rng(401)
        C = 16
        w_np = rng.uniform(0.5, 1.5, size=(C,)).astype(np.float32)
        b_np = rng.uniform(-0.2, 0.2, size=(C,)).astype(np.float32)
        steps_x = [rng.standard_normal((4, C, 6, 6)).astype(np.float32) for _ in range(4)]
        eval_x = rng.standard_normal((2, C, 6, 6)).astype(np.float32)

        with jt.flag_scope(use_cuda=0):
            rmc = jt.zeros((C,), dtype="float32")
            rvc = jt.ones((C,), dtype="float32")
            wc = jt.array(w_np)
            bc = jt.array(b_np)
            for sx in steps_x:
                nn.functional.batch_norm(jt.array(sx), rmc, rvc, wc, bc, training=True, momentum=0.1, eps=1e-5).sync()
            eval_ref = nn.functional.batch_norm(jt.array(eval_x), rmc, rvc, wc, bc, training=False, eps=1e-5).numpy()
            rmc_np, rvc_np = rmc.numpy(), rvc.numpy()

        with jt.flag_scope(use_cuda=1):
            rma = jt.zeros((C,), dtype="float32")
            rva = jt.ones((C,), dtype="float32")
            wa = jt.array(w_np)
            ba = jt.array(b_np)
            for sx in steps_x:
                nn.functional.batch_norm(jt.array(sx), rma, rva, wa, ba, training=True, momentum=0.1, eps=1e-5).sync()
            eval_acl = nn.functional.batch_norm(jt.array(eval_x), rma, rva, wa, ba, training=False, eps=1e-5).numpy()
            rma_np, rva_np = rma.numpy(), rva.numpy()

        np.testing.assert_allclose(rma_np, rmc_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(rva_np, rvc_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(eval_acl, eval_ref, rtol=1e-4, atol=1e-4)

    def test_c2_2_batchnorm_no_affine_scalar_weight_bias(self):
        """Regression for #9: scalar weight/bias in _batch_norm_training_statistics_acl."""
        rng = np.random.default_rng(402)
        x_np = rng.standard_normal((4, 8, 6, 6)).astype(np.float32)
        with jt.flag_scope(use_cuda=0):
            xc = jt.array(x_np)
            yc = nn.functional.batch_norm(xc, jt.zeros((8,)), jt.ones((8,)), 1.0, 0.0, training=True, momentum=0.1, eps=1e-5)
            gxc = jt.grad((yc * yc).mean(), xc).numpy()
            yc_np = yc.numpy()
        with jt.flag_scope(use_cuda=1):
            xa = jt.array(x_np)
            ya = nn.functional.batch_norm(xa, jt.zeros((8,)), jt.ones((8,)), 1.0, 0.0, training=True, momentum=0.1, eps=1e-5)
            gxa = jt.grad((ya * ya).mean(), xa).numpy()
            ya_np = ya.numpy()
        np.testing.assert_allclose(ya_np, yc_np, rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(gxa, gxc, rtol=2e-4, atol=2e-4)

    def test_c2_3_flash_attention_dropout_fwd_bwd_native(self):
        """Native FlashAttentionACL with 0 < dropout_p < 1 produces valid scaled fwd & finite bwd grads."""
        rng = np.random.default_rng(403)
        B, H, S, D = 2, 4, 32, 64
        q_np = rng.standard_normal((B, H, S, D)).astype(np.float32)
        k_np = rng.standard_normal((B, H, S, D)).astype(np.float32)
        v_np = rng.standard_normal((B, H, S, D)).astype(np.float32)
        dt = "bfloat16" if supports_bfloat16() else "float16"
        with jt.flag_scope(use_cuda=1):
            q = jt.array(q_np).cast(dt)
            k = jt.array(k_np).cast(dt)
            v = jt.array(v_np).cast(dt)
            out = nn.scaled_dot_product_attention(q, k, v, dropout_p=0.2)
            out_np = out.float32().numpy()
            self.assertEqual(out_np.shape, (B, H, S, D))
            self.assertTrue(np.all(np.isfinite(out_np)))
            dq, dk, dv = jt.grad((out.float32() * out.float32()).sum(), [q, k, v])
            for g in (dq, dk, dv):
                gnp = g.float32().numpy()
                self.assertTrue(np.all(np.isfinite(gnp)))
                self.assertGreater(float(np.abs(gnp).max()), 1e-2)

    def test_c2_4_scalar_folding_rsub_mod_cast_and_shared_tensor_port(self):
        """Regression for #4 & #5: scalar folding, shared tv operand, and non-finite float->int bounds."""
        rng = np.random.default_rng(404)
        x_np = rng.uniform(0.5, 5.0, size=(8, 16)).astype(np.float32)
        xi_np = rng.integers(1, 20, size=(8, 16), dtype=np.int32)
        with jt.flag_scope(use_cuda=1):
            x = jt.array(x_np)
            # rsub + remainder + cast-through scalar fold
            y1 = 1.0 - x
            y2 = jt.array(xi_np) % 7
            y3 = x + jt.array(3, dtype="int32").cast("float32")
            np.testing.assert_allclose(y1.numpy(), 1.0 - x_np, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(y2.numpy(), xi_np % 7)
            np.testing.assert_allclose(y3.numpy(), x_np + 3.0, rtol=1e-5, atol=1e-5)

            # #4 regression: same Cast / BroadcastTo / ArrayOp output used as BOTH tv and sv chain
            a = jt.array([2], dtype="int32")
            c1 = a.cast("float32")
            b1 = c1.broadcast((1,))
            out_shared_cast = c1 + b1
            np.testing.assert_allclose(out_shared_cast.numpy(), np.array([4.0], dtype=np.float32), rtol=1e-6, atol=1e-6)

            a2 = jt.array([3.0], dtype="float32")
            b2 = a2.broadcast((1,))
            out_shared_arr = a2 + b2
            np.testing.assert_allclose(out_shared_arr.numpy(), np.array([6.0], dtype=np.float32), rtol=1e-6, atol=1e-6)

            # #5 regression: non-finite / out-of-range float scalars must not trigger UB
            for bad_val in (float("inf"), float("-inf"), float("nan"), 1e38, -1e38):
                s = jt.array([bad_val], dtype="float32")
                res_f = x + s
                res_np = res_f.numpy()
                if np.isnan(bad_val):
                    self.assertTrue(np.all(np.isnan(res_np)))
                else:
                    np.testing.assert_allclose(res_np, x_np + np.float32(bad_val), rtol=1e-5, atol=1e-5)
                # Float -> int cast with extreme / non-finite scalar must not fold with UB
                res_i = jt.array(xi_np) + s.cast("int32")
                res_i.sync()
                self.assertEqual(tuple(res_i.shape), (8, 16))
