"""Native Jittor forward/backward parity tests for Batch B ACL eager optimizations."""

import unittest

import numpy as np
import pytest
import jittor as jt
from jittor import nn
from jittor.backends.acl.kernels._soc import supports_bfloat16

pytestmark = pytest.mark.npu


@unittest.skipUnless(getattr(jt.compiler, "has_acl", False), "ACL backend required")
class TestAclBatchBEagerNative(unittest.TestCase):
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

    def test_batch_norm_training_fwd_bwd_and_running_stats(self):
        rng = np.random.default_rng(201)
        dtypes = [("float32", 2e-4), ("float16", 2e-2)]
        if supports_bfloat16():
            dtypes.append(("bfloat16", 3e-2))
        for shape in ((4, 16, 8, 8), (6, 12, 10), (8, 16)):
            for dt, atol in dtypes:
                x_np = rng.standard_normal(shape).astype(np.float32)
                w_np = rng.uniform(0.5, 1.5, size=(shape[1],)).astype(np.float32)
                b_np = rng.uniform(-0.3, 0.3, size=(shape[1],)).astype(np.float32)
                rm0 = rng.uniform(-0.2, 0.2, size=(shape[1],)).astype(np.float32)
                rv0 = rng.uniform(0.5, 1.5, size=(shape[1],)).astype(np.float32)
                with jt.flag_scope(use_cuda=0):
                    xc = jt.array(x_np).cast(dt).float32() if dt != "float32" else jt.array(x_np)
                    wc = jt.array(w_np).cast(dt).float32() if dt != "float32" else jt.array(w_np)
                    bc = jt.array(b_np).cast(dt).float32() if dt != "float32" else jt.array(b_np)
                    rmc = jt.array(rm0)
                    rvc = jt.array(rv0)
                    yc = nn.functional.batch_norm(xc, rmc, rvc, wc, bc, training=True, momentum=0.1, eps=1e-5)
                    gxc, gwc, gbc = jt.grad((yc * yc).mean(), [xc, wc, bc])
                    yc_np = yc.numpy()
                    gxc_np, gwc_np, gbc_np = gxc.numpy(), gwc.numpy(), gbc.numpy()
                    rmc_np, rvc_np = rmc.numpy(), rvc.numpy()
                with jt.flag_scope(use_cuda=1):
                    xa = jt.array(x_np).cast(dt)
                    wa = jt.array(w_np).cast(dt)
                    ba = jt.array(b_np).cast(dt)
                    rma = jt.array(rm0)
                    rva = jt.array(rv0)
                    ya = nn.functional.batch_norm(xa, rma, rva, wa, ba, training=True, momentum=0.1, eps=1e-5)
                    gxa, gwa, gba = jt.grad((ya * ya).mean(), [xa, wa, ba])
                    ya_np = ya.float32().numpy()
                    gxa_np, gwa_np, gba_np = gxa.float32().numpy(), gwa.float32().numpy(), gba.float32().numpy()
                    rma_np, rva_np = rma.float32().numpy(), rva.float32().numpy()
                np.testing.assert_allclose(ya_np, yc_np, rtol=atol, atol=atol)
                np.testing.assert_allclose(gxa_np, gxc_np, rtol=atol, atol=atol)
                np.testing.assert_allclose(gwa_np, gwc_np, rtol=atol, atol=atol)
                np.testing.assert_allclose(gba_np, gbc_np, rtol=atol, atol=atol)
                np.testing.assert_allclose(rma_np, rmc_np, rtol=atol, atol=atol)
                np.testing.assert_allclose(rva_np, rvc_np, rtol=atol, atol=atol)

    def test_native_concat_stack_and_unaliased_assign(self):
        rng = np.random.default_rng(202)
        arrs = [rng.standard_normal((3, 5, 4)).astype(np.float32) for _ in range(4)]
        with jt.flag_scope(use_cuda=1):
            xs = [jt.array(a) for a in arrs]
            cat_out = jt.concat(xs, dim=1)
            np.testing.assert_allclose(cat_out.numpy(), np.concatenate(arrs, axis=1), rtol=1e-5, atol=1e-5)
            stk_out = jt.stack(xs, dim=1)
            np.testing.assert_allclose(stk_out.numpy(), np.stack(arrs, axis=1), rtol=1e-5, atol=1e-5)
            grads = jt.grad((stk_out * 1.5).sum(), xs)
            for g in grads:
                np.testing.assert_allclose(g.numpy(), np.full((3, 5, 4), 1.5, dtype=np.float32), rtol=1e-5, atol=1e-5)
            dst = jt.empty((3, 5, 4), dtype="float32")
            dst.assign(xs[0] + xs[1])
            np.testing.assert_allclose(dst.numpy(), arrs[0] + arrs[1], rtol=1e-5, atol=1e-5)
