"""Native Jittor parity & regression tests for Batch C1 ACL optimizations."""

import unittest

import numpy as np
import pytest
import jittor as jt
from jittor import nn
from jittor.backends.acl.kernels._soc import allow_reduced_precision, supports_bfloat16
from jittor.backends.acl.kernels.normalization import layer_norm_acl
from jittor.backends.acl.kernels.ops.setitem_op import normalize_acl_single_axis_index

pytestmark = pytest.mark.npu


@unittest.skipUnless(getattr(jt.compiler, "has_acl", False), "ACL backend required")
class TestAclBatchC1PresetModelsNative(unittest.TestCase):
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

    def test_single_axis_index_copy_and_slab_recycle_safety(self):
        """Regression for #3: normalizing negative/positive indices across slab recycling."""
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            buf = jt.zeros((2, 4, 16, 8), dtype="float32")
            # Repeatedly create, sync, and drop 1-D index Vars so slab var_ptr recycles
            for step in range(24):
                raw_idx = -((step % 16) + 1) if (step % 2 == 0) else (step % 16)
                expected_pos = raw_idx if raw_idx >= 0 else 16 + raw_idx
                idx = jt.array([raw_idx], dtype="int64")
                norm = normalize_acl_single_axis_index(idx, 16)
                self.assertEqual(int(norm.numpy()[0]), expected_pos)
                val = jt.full((2, 4, 1, 8), float(step + 1), dtype="float32")
                buf[:, :, idx, :] = val
                jt.sync_all()
                np.testing.assert_allclose(
                    buf[:, :, expected_pos, :].numpy(),
                    np.full((2, 4, 8), float(step + 1), dtype=np.float32),
                    rtol=1e-6,
                    atol=1e-6,
                )
                del idx, norm, val

    def test_mixed_linear_uses_amp_compute_dtype(self):
        data = np.arange(64, dtype=np.float32).reshape(4, 16) / 16
        w_np = np.ones((8, 16), dtype=np.float16)
        expected = np.repeat(data.sum(1, keepdims=True), 8, axis=1)
        policies = [
            (0, "float32", 1e-3),
            (jt.amp_flags.prefer16, "float16", 1e-2),
            (jt.amp_flags.prefer32, "float32", 1e-3),
        ]
        if supports_bfloat16():
            policies.append((jt.amp_flags.prefer_bfloat16, "bfloat16", 2e-2))

        with jt.flag_scope(use_cuda=1):
            for amp_reg, expected_dtype, tol in policies:
                with jt.flag_scope(amp_reg=amp_reg):
                    x = jt.array(data).start_grad()
                    w = jt.array(w_np).start_grad()
                    result = jt.nn.matmul_transpose(x, w)
                    self.assertEqual(str(result.dtype), expected_dtype)
                    np.testing.assert_allclose(result.float32().numpy(), expected, atol=tol, rtol=tol)
                    grad_w_out = np.arange(32, dtype=np.float32).reshape(4, 8) / 32
                    dx, dw = jt.grad((result * jt.array(grad_w_out).cast(expected_dtype)).sum(), [x, w])
                    self.assertEqual(str(dx.dtype), "float32")
                    self.assertEqual(str(dw.dtype), "float16")
                    exp_dx = grad_w_out @ w_np.astype(np.float32)
                    exp_dw = grad_w_out.T @ data
                    np.testing.assert_allclose(dx.float32().numpy(), exp_dx, atol=tol, rtol=tol)
                    np.testing.assert_allclose(dw.float32().numpy(), exp_dw, atol=tol, rtol=tol)

    def test_mixed_bmm_and_3d_matmul_amp_policies_and_grad_dtypes(self):
        rng = np.random.default_rng(18804)
        a_np = (rng.standard_normal((2, 4, 8)) / 4).astype(np.float32)
        b_np = (rng.standard_normal((2, 8, 6)) / 4).astype(np.float16)
        w_out = (rng.standard_normal((2, 4, 6)) / 4).astype(np.float32)
        expected = np.matmul(a_np, b_np.astype(np.float32))
        exp_da = np.matmul(w_out, b_np.astype(np.float32).transpose(0, 2, 1))
        exp_db = np.matmul(a_np.transpose(0, 2, 1), w_out)

        policies = [
            (0, "float32", 1e-3),
            (jt.amp_flags.prefer16, "float16", 1e-2),
            (jt.amp_flags.prefer32, "float32", 1e-3),
        ]
        if supports_bfloat16():
            policies.append((jt.amp_flags.prefer_bfloat16, "bfloat16", 2e-2))

        with jt.flag_scope(use_cuda=1):
            for op in (jt.nn.bmm, jt.nn.matmul):
                for amp_reg, expected_dtype, tol in policies:
                    with jt.flag_scope(amp_reg=amp_reg):
                        a = jt.array(a_np).start_grad()
                        b = jt.array(b_np).start_grad()
                        out = op(a, b)
                        self.assertEqual(str(out.dtype), expected_dtype)
                        np.testing.assert_allclose(out.float32().numpy(), expected, atol=tol, rtol=tol)
                        da, db = jt.grad((out * jt.array(w_out).cast(expected_dtype)).sum(), [a, b])
                        self.assertEqual(str(da.dtype), "float32")
                        self.assertEqual(str(db.dtype), "float16")
                        np.testing.assert_allclose(da.float32().numpy(), exp_da, atol=tol, rtol=tol)
                        np.testing.assert_allclose(db.float32().numpy(), exp_db, atol=tol, rtol=tol)

    def test_float32_activation_with_half_affine(self):
        data = np.arange(64, dtype=np.float32).reshape(4, 16) / 17
        centered = data - data.mean(-1, keepdims=True)
        expected = centered / np.sqrt((centered ** 2).mean(-1, keepdims=True) + 1e-5)
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            x = jt.array(data)
            weight = jt.ones((16,), dtype="float16")
            bias = jt.zeros((16,), dtype="float16")
            result = layer_norm_acl(x, (16,), weight, bias, 1e-5)
            self.assertEqual(str(weight.dtype), "float16")
            self.assertEqual(str(result.dtype), "float32")
            np.testing.assert_allclose(result.numpy(), expected, atol=1e-4, rtol=1e-4)

    def test_layer_norm_affine_false_partial_and_invalid_shape(self):
        """Regression for #9: elementwise_affine=False, partial affine, and norm_shape validation."""
        rng = np.random.default_rng(302)
        x_np = rng.standard_normal((4, 12, 64)).astype(np.float32)
        w_np = rng.uniform(0.5, 1.5, size=(64,)).astype(np.float32)
        b_np = rng.uniform(-0.3, 0.3, size=(64,)).astype(np.float32)
        dtypes = [("float32", 1e-4), ("float16", 1e-2)]
        if supports_bfloat16():
            dtypes.append(("bfloat16", 2e-2))
        for dt, atol in dtypes:
            for mode in ("no_affine", "weight_only", "bias_only"):
                with jt.flag_scope(use_cuda=0):
                    xc = jt.array(x_np).cast(dt).float32() if dt != "float32" else jt.array(x_np)
                    wc = (jt.array(w_np).cast(dt).float32() if dt != "float32" else jt.array(w_np)) if mode == "weight_only" else None
                    bc = (jt.array(b_np).cast(dt).float32() if dt != "float32" else jt.array(b_np)) if mode == "bias_only" else None
                    yc = nn.functional.layer_norm(
                        xc, (64,), weight=wc, bias=bc, eps=1e-5, elementwise_affine=(mode != "no_affine")
                    )
                    targets_c = [xc] + ([wc] if wc is not None else []) + ([bc] if bc is not None else [])
                    grads_c = [g.numpy() for g in jt.grad((yc * yc).mean(), targets_c)]
                    yc_np = yc.numpy()
                with jt.flag_scope(use_cuda=1):
                    xa = jt.array(x_np).cast(dt)
                    wa = jt.array(w_np).cast(dt) if mode == "weight_only" else None
                    ba = jt.array(b_np).cast(dt) if mode == "bias_only" else None
                    ya = nn.functional.layer_norm(
                        xa, (64,), weight=wa, bias=ba, eps=1e-5, elementwise_affine=(mode != "no_affine")
                    )
                    targets_a = [xa] + ([wa] if wa is not None else []) + ([ba] if ba is not None else [])
                    grads_a = [g.float32().numpy() for g in jt.grad((ya * ya).mean(), targets_a)]
                    ya_np = ya.float32().numpy()
                np.testing.assert_allclose(ya_np, yc_np, rtol=atol, atol=atol)
                for ga, gc in zip(grads_a, grads_c):
                    np.testing.assert_allclose(ga, gc, rtol=atol, atol=atol)
        # Invalid normalized_shape must return None cleanly from layer_norm_acl
        with jt.flag_scope(use_cuda=1):
            x = jt.randn((2, 8, 16))
            self.assertIsNone(layer_norm_acl(x, (), None, None, 1e-5))
            self.assertIsNone(layer_norm_acl(x, (32,), None, None, 1e-5))
            self.assertIsNone(layer_norm_acl(x, (1, 2, 8, 16), None, None, 1e-5))

    def test_addmm_fused_bias_and_allow_reduced_precision(self):
        from jittor._runtime.dispatch import try_dispatch
        rng = np.random.default_rng(303)
        bias_np = rng.standard_normal((16,)).astype(np.float32)
        m1_np = rng.standard_normal((8, 32)).astype(np.float32)
        m2_np = rng.standard_normal((32, 16)).astype(np.float32)
        with jt.flag_scope(use_cuda=1):
            with jt.flag_scope(acl_allow_hf32=0):
                self.assertFalse(allow_reduced_precision())
            b = jt.array(bias_np)
            m1 = jt.array(m1_np)
            m2 = jt.array(m2_np)
            y = try_dispatch("nn.addmm", m1, m2, b)
            self.assertIsNotNone(y)
            ref = bias_np + (m1_np @ m2_np)
            np.testing.assert_allclose(y.numpy(), ref, rtol=1e-4, atol=1e-4)
            gb, gm1, gm2 = jt.grad((y * y).sum(), [b, m1, m2])
            dy = 2.0 * ref
            np.testing.assert_allclose(gb.numpy(), dy.sum(axis=0), rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(gm1.numpy(), dy @ m2_np.T, rtol=1e-3, atol=1e-3)
            np.testing.assert_allclose(gm2.numpy(), m1_np.T @ dy, rtol=1e-3, atol=1e-3)

    def test_zero_copy_leading_slice_view(self):
        with jt.flag_scope(use_cuda=1), jt.no_grad():
            base = jt.arange(60, dtype="float32").reshape((5, 3, 4))
            base.sync()
            s0 = base[0]
            s1 = base[2]
            s_range = base[1:4]
            self.assertTrue(s0._storage_is_contiguous())
            self.assertTrue(s1._storage_is_contiguous())
            self.assertTrue(s_range._storage_is_contiguous())
            base_np = np.arange(60, dtype=np.float32).reshape((5, 3, 4))
            np.testing.assert_allclose(s0.numpy(), base_np[0])
            np.testing.assert_allclose(s1.numpy(), base_np[2])
            np.testing.assert_allclose(s_range.numpy(), base_np[1:4])
