"""Forward + backward parity tests for ACL Batch 2 native aclnn ops."""

import unittest
import numpy as np
import jittor as jt
from jittor import nn


def _has_acl():
    return getattr(jt.compiler, "has_acl", False)


@unittest.skipUnless(_has_acl(), "ACL backend not available")
class TestACLBatch2Ops(unittest.TestCase):
    def setUp(self):
        self._prev_acl = jt.flags.use_cuda
        jt.flags.use_cuda = 1

    def tearDown(self):
        jt.flags.use_cuda = self._prev_acl

    def _check_cpu_parity(self, fn, arrays, dtypes=("float32", "bfloat16"), atol_f32=1e-4, atol_bf16=2e-2):
        for dt in dtypes:
            atol = atol_bf16 if dt == "bfloat16" else atol_f32
            with jt.flag_scope(use_cuda=0):
                if dt == "bfloat16":
                    cpu_in = [jt.array(a.astype(np.float32)).cast("bfloat16").float32() for a in arrays]
                else:
                    cpu_in = [jt.array(a.astype(np.float32)) for a in arrays]
                cpu_y = fn(*cpu_in)
                cpu_loss = cpu_y.sum()
                cpu_grads = jt.grad(cpu_loss, cpu_in)
                cpu_y_np = cpu_y.numpy().astype(np.float32)
                cpu_g_np = [g.numpy().astype(np.float32) for g in cpu_grads]
            with jt.flag_scope(use_cuda=1):
                acl_in = [jt.array(a.astype(np.float32)).cast(dt) for a in arrays]
                acl_y = fn(*acl_in)
                acl_loss = acl_y.sum()
                acl_grads = jt.grad(acl_loss, acl_in)
                acl_y_np = acl_y.float32().numpy()
                acl_g_np = [g.float32().numpy() for g in acl_grads]
            np.testing.assert_allclose(acl_y_np, cpu_y_np, rtol=atol, atol=atol)
            for ag, cg in zip(acl_g_np, cpu_g_np):
                np.testing.assert_allclose(ag, cg, rtol=atol, atol=atol)

    def test_activations_grad(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal((8, 32)).astype(np.float32)
        import torch
        import torch.nn.functional as F

        self._check_cpu_parity(lambda a: nn.mish(a), [x])
        self._check_cpu_parity(lambda a: nn.log_sigmoid(a), [x])
        self._check_cpu_parity(lambda a: nn.softplus(a, beta=1.5, threshold=15.0), [x])
        self._check_cpu_parity(lambda a: F.selu(a), [x])
        self._check_cpu_parity(lambda a: nn.elu(a, alpha=1.2), [x])
        self._check_cpu_parity(lambda a: F.celu(a, alpha=1.3), [x])
        self._check_cpu_parity(lambda a: nn.hardswish(a), [x])
        self._check_cpu_parity(lambda a: nn.hardsigmoid(a), [x])
        self._check_cpu_parity(lambda a: F.hardtanh(a, min_val=-0.8, max_val=0.7), [x])

    def test_prelu_and_glu_grad(self):
        rng = np.random.default_rng(43)
        x = rng.standard_normal((4, 8, 6)).astype(np.float32)
        w = rng.uniform(0.1, 0.5, size=(8,)).astype(np.float32)
        self._check_cpu_parity(lambda a, b: nn.prelu(a, b), [x, w])
        self._check_cpu_parity(lambda a: nn.glu(a, dim=-1), [x])

    def test_losses_grad(self):
        rng = np.random.default_rng(44)
        logits = rng.standard_normal((16, 10)).astype(np.float32)
        probs = rng.uniform(0.05, 0.95, size=(16, 10)).astype(np.float32)
        target_f = rng.uniform(0.0, 1.0, size=(16, 10)).astype(np.float32)
        target_i = rng.integers(0, 10, size=(16,), dtype=np.int64)
        for red in ("none", "mean", "sum"):
            self._check_cpu_parity(
                lambda a: nn.binary_cross_entropy(a, jt.array(target_f).cast(a.dtype).stop_grad(), reduction=red),
                [probs],
            )
            self._check_cpu_parity(
                lambda a: nn.binary_cross_entropy_with_logits(a, jt.array(target_f).cast(a.dtype).stop_grad(), reduction=red),
                [logits],
            )
            self._check_cpu_parity(
                lambda a, b: nn.smooth_l1_loss(a, b, reduction=red, beta=0.5),
                [logits, target_f],
            )
            self._check_cpu_parity(
                lambda a: nn.nll_loss(nn.log_softmax(a, dim=-1), jt.array(target_i).stop_grad(), reduction=red),
                [logits],
            )
            self._check_cpu_parity(
                lambda a: nn.cross_entropy_loss(a, jt.array(target_i).stop_grad(), reduction=red),
                [logits],
            )

    def test_rsqrt_fp16_small_input_grad(self):
        for amp_reg in (0, jt.amp_flags.prefer16):
            for scale in (0.0, 2.0 ** -20):
                with jt.flag_scope(amp_reg=amp_reg):
                    x = jt.array(np.full((8, 16), 1e-6, np.float32)).cast("float16")
                    y = jt.rsqrt(x)
                    dx = jt.grad((y * scale).sum(), [x])[0]
                    dx_np = dx.numpy()
                    y_np = y.numpy()
                self.assertEqual(str(dx.dtype), "float16")
                self.assertTrue(np.all(np.isfinite(dx_np)), f"non-finite grad for amp_reg={amp_reg}, scale={scale}")
                expected = (-0.5 * scale * y_np.astype(np.float64) ** 3).astype(np.float16)
                np.testing.assert_array_equal(dx_np, expected)

    def test_clamp_and_unary_grad(self):
        rng = np.random.default_rng(45)
        x = rng.standard_normal((8, 16)).astype(np.float32)
        xp = np.abs(x) + 0.25
        import torch

        self._check_cpu_parity(lambda a: jt.clamp(a, -0.5, 0.6), [x])
        self._check_cpu_parity(lambda a: jt.clamp(a, min_v=-0.5), [x])
        self._check_cpu_parity(lambda a: jt.clamp(a, max_v=0.6), [x])
        self._check_cpu_parity(lambda a: jt.rsqrt(a), [xp])
        self._check_cpu_parity(lambda a: jt.log2(a), [xp])
        self._check_cpu_parity(lambda a: jt.expm1(a), [x * 0.5])
        self._check_cpu_parity(lambda a: torch.reciprocal(a), [xp])
        self._check_cpu_parity(lambda a: torch.sign(a), [x])
        self._check_cpu_parity(lambda a: torch.trunc(a), [x * 3.0])

        special = jt.array(np.array([0.0, 1.5, -2.5, np.nan, np.inf, -np.inf], dtype=np.float32))
        for dt in ("float32", "bfloat16"):
            s = special.cast(dt)
            np.testing.assert_array_equal(jt.isnan(s).numpy(), [False, False, False, True, False, False])
            np.testing.assert_array_equal(jt.isinf(s).numpy(), [False, False, False, False, True, True])
            np.testing.assert_array_equal(jt.isfinite(s).numpy(), [True, True, True, False, False, False])

    def test_logaddexp_and_reductions_grad(self):
        rng = np.random.default_rng(46)
        a = rng.standard_normal((4, 8, 16)).astype(np.float32)
        b = rng.standard_normal((1, 8, 16)).astype(np.float32)
        import torch
        import torch.nn.functional as F

        self._check_cpu_parity(lambda x, y: torch.logaddexp(x, y), [a, b])
        self._check_cpu_parity(lambda x: torch.logsumexp(x, dim=-1, keepdim=False), [a])
        self._check_cpu_parity(lambda x: torch.logsumexp(x, dim=(0, 2), keepdim=True), [a])
        self._check_cpu_parity(lambda x: torch.var(x, dim=-1, correction=1, keepdim=False), [a])
        self._check_cpu_parity(lambda x: torch.std(x, dim=-1, correction=1, keepdim=True), [a])

        x4 = rng.standard_normal((2, 8, 8, 8)).astype(np.float32)
        w = rng.uniform(0.5, 1.5, size=(8,)).astype(np.float32)
        bias = rng.standard_normal((8,)).astype(np.float32)
        self._check_cpu_parity(lambda x, gw, gb: F.group_norm(x, 4, gw, gb), [x4, w, bias])
