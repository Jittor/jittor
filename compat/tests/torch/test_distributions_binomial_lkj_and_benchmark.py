"""Tests for torch.distributions.Binomial, LKJCholesky, and torch.utils.benchmark."""
import math
import unittest

import numpy as np
import jittor as jt
import torch
from torch.distributions import Binomial, Distribution, LKJCholesky
from torch.distributions.binomial import Binomial as SubmoduleBinomial
from torch.distributions.lkj_cholesky import LKJCholesky as SubmoduleLKJCholesky
import torch.utils.benchmark as benchmark

from jittor._runtime.fallback import forbid_backend_fallbacks


class TestBinomialAndLKJCholesky(unittest.TestCase):
    def _verify_binomial(self, device):
        probs = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32, device=device)
        dist = Binomial(total_count=5, probs=probs)
        self.assertIs(Binomial, SubmoduleBinomial)
        self.assertIsInstance(dist, Distribution)
        self.assertEqual(dist.batch_shape, (3,))
        self.assertEqual(dist.event_shape, ())
        np.testing.assert_allclose(dist.mean.cpu().numpy(), [1.0, 2.5, 4.0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dist.variance.cpu().numpy(), [0.8, 1.25, 0.8], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(dist.mode.cpu().numpy(), [1.0, 3.0, 4.0], rtol=1e-5, atol=1e-5)

        k = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float32, device=device)
        lp = dist.log_prob(k)
        self.assertEqual(lp.device.type, device)
        expected_lp = np.array([
            math.log(math.comb(5, 1) * (0.2 ** 1) * (0.8 ** 4)),
            math.log(math.comb(5, 2) * (0.5 ** 5)),
            math.log(math.comb(5, 4) * (0.8 ** 4) * (0.2 ** 1)),
        ], dtype=np.float32)
        np.testing.assert_allclose(lp.cpu().numpy(), expected_lp, rtol=1e-4, atol=1e-4)

        support = dist.enumerate_support(expand=True)
        self.assertEqual(tuple(support.shape), (6, 3))
        ent = dist.entropy()
        self.assertEqual(tuple(ent.shape), (3,))
        self.assertTrue(bool((ent > 0).all().item()))

        # Small total_count (on-device Bernoulli sum) and large total_count
        s_small = dist.sample((4,))
        self.assertEqual(tuple(s_small.shape), (4, 3))
        self.assertEqual(s_small.device.type, device)
        self.assertTrue(bool(((s_small >= 0) & (s_small <= 5)).all().item()))

        dist_large = Binomial(total_count=200, probs=probs)
        s_large = dist_large.sample((3,))
        self.assertEqual(tuple(s_large.shape), (3, 3))
        self.assertEqual(s_large.device.type, device)
        self.assertTrue(bool(((s_large >= 0) & (s_large <= 200)).all().item()))

        expanded = dist.expand((2, 3))
        self.assertEqual(expanded.batch_shape, (2, 3))

    def _verify_lkj(self, device):
        conc = torch.tensor([1.0, 2.5], dtype=torch.float32, device=device)
        dist = LKJCholesky(dim=3, concentration=conc)
        self.assertIs(LKJCholesky, SubmoduleLKJCholesky)
        self.assertIsInstance(dist, Distribution)
        self.assertEqual(dist.batch_shape, (2,))
        self.assertEqual(dist.event_shape, (3, 3))

        sample = dist.sample((4,))
        self.assertEqual(tuple(sample.shape), (4, 2, 3, 3))
        self.assertEqual(sample.device.type, device)
        s_np = sample.cpu().numpy()
        # Lower triangular, positive diagonal, correlation matrix has unit diagonal
        upper = np.triu(s_np, k=1)
        np.testing.assert_allclose(upper, 0.0, atol=1e-6)
        diag = np.diagonal(s_np, axis1=-2, axis2=-1)
        self.assertTrue(np.all(diag > 0))
        corr = np.matmul(s_np, np.swapaxes(s_np, -1, -2))
        corr_diag = np.diagonal(corr, axis1=-2, axis2=-1)
        np.testing.assert_allclose(corr_diag, 1.0, rtol=1e-4, atol=1e-4)

        lp = dist.log_prob(sample)
        self.assertEqual(tuple(lp.shape), (4, 2))
        self.assertEqual(lp.device.type, device)
        self.assertTrue(np.all(np.isfinite(lp.cpu().numpy())))

        # Exact closed-form check for dim=2, concentration=1.0:
        # L = [[1, 0], [r, sqrt(1-r^2)]], uniform on r in (-1, 1) -> density wrt L_11?
        # PyTorch formula at dim=2, eta=1: order = [0], normalize_term = log(2), so log_prob = -log(2)
        d2 = LKJCholesky(dim=2, concentration=torch.tensor(1.0, dtype=torch.float32, device=device))
        l2 = torch.tensor([[1.0, 0.0], [0.6, 0.8]], dtype=torch.float32, device=device)
        np.testing.assert_allclose(d2.log_prob(l2).cpu().numpy(), -math.log(2.0), rtol=1e-5, atol=1e-5)

    def test_binomial_and_lkj_cpu(self):
        self._verify_binomial("cpu")
        self._verify_lkj("cpu")

    @unittest.skipUnless(jt.has_cuda, "requires a real CUDA device")
    def test_binomial_and_lkj_cuda(self):
        before = jt.core.backend_fallback_count()
        with jt.runtime.scope(use_cuda=1, backend_fallback="error"), forbid_backend_fallbacks():
            self._verify_binomial("cuda")
            self._verify_lkj("cuda")
        self.assertEqual(jt.core.backend_fallback_count() - before, 0)

    def test_torch_utils_benchmark_timer_and_compare(self):
        x = torch.randn(32, 32)
        t = benchmark.Timer(
            stmt="y = x + 1.0",
            globals={"x": x},
            label="add",
            sub_label="32x32",
            description="cpu",
        )
        m1 = t.timeit(10)
        self.assertIsInstance(m1, benchmark.Measurement)
        self.assertEqual(m1.number_per_run, 10)
        self.assertGreater(m1.median, 0.0)
        self.assertIn("add", repr(m1))

        m2 = t.blocked_autorange(min_run_time=0.01)
        self.assertGreaterEqual(len(m2.raw_times), 3)
        self.assertGreater(m2.mean, 0.0)

        m3 = t.adaptive_autorange(min_run_time=0.005, max_run_time=0.05)
        self.assertGreaterEqual(len(m3.raw_times), 1)

        cmp_table = benchmark.Compare([m1, m2])
        self.assertIsNone(cmp_table.trim_significant_figures())
        self.assertIn("cpu", str(cmp_table))


if __name__ == "__main__":
    unittest.main()
