"""Targeted CPU + CUDA tests for _foreach_*, __torch_function__, and extra distributions."""
import math
import unittest

import numpy as np
import torch


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


class _TensorLikeBox:
    """Minimal non-Tensor object exercising the __torch_function__ protocol."""

    def __init__(self, data):
        self.data = data

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func is torch.stack:
            seq = args[0]
            dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
            return cls(torch.stack([b.data for b in seq], dim=dim))
        if func is torch.cat:
            seq = args[0]
            dim = kwargs.get("dim", args[1] if len(args) > 1 else 0)
            return cls(torch.cat([b.data for b in seq], dim=dim))
        if func is torch.gather:
            box = args[0]
            return cls(torch.gather(box.data, args[1], args[2], **kwargs))
        if func in (torch.zeros_like, torch.ones_like, torch.empty_like, torch.full_like):
            box = args[0]
            return cls(func(box.data, *args[1:], **kwargs))
        return NotImplemented


class TestForeachAndTorchFunction(unittest.TestCase):
    def test_foreach_unary_and_binary_cpu_cuda(self):
        for dev in _devices():
            xs = [
                torch.tensor([-1.5, 2.0, -3.5], device=dev),
                torch.tensor([0.5, -4.0], device=dev),
            ]
            ys = [
                torch.tensor([1.0, 2.0, 3.0], device=dev),
                torch.tensor([2.0, 5.0], device=dev),
            ]
            added = torch._foreach_add(xs, 2.5)
            self.assertIsInstance(added, tuple)
            self.assertTrue(all(t.device.type == dev for t in added))
            np.testing.assert_allclose(added[0].cpu().numpy(), [1.0, 4.5, -1.0], atol=1e-5)

            added_list = torch._foreach_add(xs, ys, alpha=2.0)
            np.testing.assert_allclose(added_list[0].cpu().numpy(), [0.5, 6.0, 2.5], atol=1e-5)
            np.testing.assert_allclose(added_list[1].cpu().numpy(), [4.5, 6.0], atol=1e-5)

            subbed = torch._foreach_sub(xs, ys, alpha=0.5)
            np.testing.assert_allclose(subbed[0].cpu().numpy(), [-2.0, 1.0, -5.0], atol=1e-5)

            muled = torch._foreach_mul(xs, ys)
            np.testing.assert_allclose(muled[0].cpu().numpy(), [-1.5, 4.0, -10.5], atol=1e-5)

            abs_res = torch._foreach_abs(xs)
            np.testing.assert_allclose(abs_res[0].cpu().numpy(), [1.5, 2.0, 3.5], atol=1e-5)

            neg_res = torch._foreach_neg(xs)
            np.testing.assert_allclose(neg_res[0].cpu().numpy(), [1.5, -2.0, 3.5], atol=1e-5)

            lerped = torch._foreach_lerp(xs, ys, 0.5)
            np.testing.assert_allclose(lerped[0].cpu().numpy(), [-0.25, 2.0, -0.25], atol=1e-5)

            acmul = torch._foreach_addcmul(xs, ys, ys, value=0.5)
            np.testing.assert_allclose(acmul[0].cpu().numpy(), [-1.0, 4.0, 1.0], atol=1e-5)

            norms = torch._foreach_norm(ys)
            np.testing.assert_allclose(norms[0].cpu().numpy(), math.sqrt(14.0), atol=1e-5)

            clones = [t.clone() for t in xs]
            ret = torch._foreach_add_(clones, 1.0)
            self.assertIsNone(ret)
            np.testing.assert_allclose(clones[0].cpu().numpy(), [-0.5, 3.0, -2.5], atol=1e-5)

            ret2 = torch._foreach_abs_(clones)
            self.assertIsNone(ret2)
            np.testing.assert_allclose(clones[0].cpu().numpy(), [0.5, 3.0, 2.5], atol=1e-5)

            dst = [torch.zeros_like(t) for t in ys]
            torch._foreach_copy_(dst, ys)
            np.testing.assert_allclose(dst[1].cpu().numpy(), [2.0, 5.0], atol=1e-5)

    def test_torch_function_dispatch_and_gather_out(self):
        for dev in _devices():
            b1 = _TensorLikeBox(torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev))
            b2 = _TensorLikeBox(torch.tensor([[5.0, 6.0], [7.0, 8.0]], device=dev))

            stacked = torch.stack([b1, b2], dim=0)
            self.assertIsInstance(stacked, _TensorLikeBox)
            self.assertEqual(tuple(stacked.data.shape), (2, 2, 2))
            self.assertEqual(stacked.data.device.type, dev)

            catted = torch.cat([b1, b2], dim=0)
            self.assertIsInstance(catted, _TensorLikeBox)
            self.assertEqual(tuple(catted.data.shape), (4, 2))

            idx = torch.tensor([[1, 0], [0, 1]], dtype=torch.long, device=dev)
            gathered = torch.gather(b1, 1, idx)
            self.assertIsInstance(gathered, _TensorLikeBox)
            np.testing.assert_allclose(gathered.data.cpu().numpy(), [[2.0, 1.0], [3.0, 4.0]])

            out_buf = torch.zeros(2, 2, device=dev)
            res = torch.gather(b1.data, 1, idx, out=out_buf)
            self.assertIs(res, out_buf)
            np.testing.assert_allclose(out_buf.cpu().numpy(), [[2.0, 1.0], [3.0, 4.0]])

            zl = torch.zeros_like(b1)
            self.assertIsInstance(zl, _TensorLikeBox)
            self.assertEqual(float(zl.data.abs().sum().item()), 0.0)

            nt = torch.nested.nested_tensor(
                [torch.zeros(3, device=dev), torch.ones(5, device=dev)],
                layout=torch.strided,
            )
            sz = nt._nested_tensor_size()
            np.testing.assert_array_equal(sz.cpu().numpy(), [[3], [5]])


class TestExtraDistributions(unittest.TestCase):
    def test_all_16_extra_distributions_cpu_cuda(self):
        D = torch.distributions
        for dev in _devices():
            def t(val):
                return torch.tensor(val, dtype=torch.float32, device=dev)

            # 1. Cauchy
            d = D.Cauchy(t(1.0), t(2.0))
            s = d.rsample((4,))
            self.assertEqual(tuple(s.shape), (4,))
            self.assertEqual(s.device.type, dev)
            np.testing.assert_allclose(
                d.log_prob(t(1.0)).cpu().numpy(), -math.log(2.0 * math.pi), atol=1e-5
            )
            np.testing.assert_allclose(d.cdf(t(1.0)).cpu().numpy(), 0.5, atol=1e-5)

            # 2. Chi2
            d = D.Chi2(t(4.0))
            self.assertEqual(tuple(d.rsample((3,)).shape), (3,))
            np.testing.assert_allclose(d.mean.cpu().numpy(), 4.0, atol=1e-5)
            np.testing.assert_allclose(d.df.cpu().numpy(), 4.0, atol=1e-5)

            # 3. ContinuousBernoulli
            d = D.ContinuousBernoulli(probs=t([0.3, 0.5]))
            self.assertEqual(tuple(d.rsample((3,)).shape), (3, 2))
            self.assertTrue(np.all(np.isfinite(d.log_prob(t([0.4, 0.6])).cpu().numpy())))

            # 4. FisherSnedecor
            d = D.FisherSnedecor(t(5.0), t(8.0))
            self.assertEqual(tuple(d.rsample((3,)).shape), (3,))
            np.testing.assert_allclose(d.mean.cpu().numpy(), 8.0 / 6.0, atol=1e-5)
            self.assertTrue(np.isfinite(float(d.log_prob(t(1.2)).item())))

            # 5. HalfCauchy
            d = D.HalfCauchy(t(2.0))
            s = d.rsample((4,))
            self.assertTrue(bool((s >= 0).all().item()))
            np.testing.assert_allclose(
                d.log_prob(t(0.0)).cpu().numpy(), math.log(2.0 / math.pi) - math.log(2.0), atol=1e-5
            )

            # 6. HalfNormal
            d = D.HalfNormal(t(2.0))
            s = d.rsample((4,))
            self.assertTrue(bool((s >= 0).all().item()))
            np.testing.assert_allclose(d.mean.cpu().numpy(), 2.0 * math.sqrt(2.0 / math.pi), atol=1e-5)

            # 7. InverseGamma
            d = D.InverseGamma(t(3.0), t(4.0))
            self.assertEqual(tuple(d.rsample((3,)).shape), (3,))
            np.testing.assert_allclose(d.mean.cpu().numpy(), 2.0, atol=1e-5)
            self.assertTrue(np.isfinite(float(d.log_prob(t(1.5)).item())))

            # 8. Kumaraswamy
            d = D.Kumaraswamy(t(2.0), t(3.0))
            s = d.rsample((4,))
            self.assertTrue(bool(((s > 0) & (s < 1)).all().item()))
            self.assertTrue(np.isfinite(float(d.log_prob(t(0.5)).item())))

            # 9. Laplace
            d = D.Laplace(t(1.0), t(2.0))
            self.assertEqual(tuple(d.rsample((4,)).shape), (4,))
            np.testing.assert_allclose(d.log_prob(t(1.0)).cpu().numpy(), -math.log(4.0), atol=1e-5)
            np.testing.assert_allclose(d.variance.cpu().numpy(), 8.0, atol=1e-5)

            # 10. LowRankMultivariateNormal
            loc = torch.zeros(3, device=dev)
            cov_factor = torch.tensor([[1.0], [0.5], [0.2]], device=dev)
            cov_diag = torch.tensor([1.0, 1.0, 1.0], device=dev)
            d = D.LowRankMultivariateNormal(loc, cov_factor, cov_diag)
            s = d.rsample((4,))
            self.assertEqual(tuple(s.shape), (4, 3))
            lp = d.log_prob(s)
            self.assertEqual(tuple(lp.shape), (4,))
            self.assertTrue(np.all(np.isfinite(lp.cpu().numpy())))

            # 11. MixtureSameFamily
            mix = D.Categorical(probs=t([0.3, 0.7]))
            comp = D.Normal(t([-1.0, 2.0]), t([0.5, 1.0]))
            d = D.MixtureSameFamily(mix, comp)
            s = d.sample((5,))
            self.assertEqual(tuple(s.shape), (5,))
            np.testing.assert_allclose(d.mean.cpu().numpy(), 0.3 * (-1.0) + 0.7 * 2.0, atol=1e-5)
            self.assertTrue(np.all(np.isfinite(d.log_prob(s).cpu().numpy())))

            # 12. Multinomial
            d = D.Multinomial(total_count=5, probs=t([0.2, 0.3, 0.5]))
            s = d.sample((4,))
            self.assertEqual(tuple(s.shape), (4, 3))
            np.testing.assert_allclose(s.sum(-1).cpu().numpy(), [5, 5, 5, 5], atol=1e-5)
            self.assertTrue(np.isfinite(float(d.log_prob(t([1.0, 1.0, 3.0])).item())))

            # 13. OneHotCategoricalStraightThrough
            probs = t([0.2, 0.3, 0.5]).requires_grad_(True)
            d = D.OneHotCategoricalStraightThrough(probs=probs)
            s = d.rsample()
            self.assertEqual(tuple(s.shape), (3,))
            self.assertTrue(s.requires_grad)

            # 14. Pareto
            d = D.Pareto(t(2.0), t(3.0))
            s = d.rsample((4,))
            self.assertTrue(bool((s >= 2.0).all().item()))
            np.testing.assert_allclose(d.mean.cpu().numpy(), 3.0, atol=1e-5)

            # 15. VonMises
            d = D.VonMises(t(0.5), t(2.0))
            s = d.sample((4,))
            self.assertEqual(tuple(s.shape), (4,))
            self.assertEqual(s.device.type, dev)
            self.assertTrue(np.all(np.isfinite(d.log_prob(s).cpu().numpy())))

            # 16. Weibull
            d = D.Weibull(t(2.0), t(1.5))
            s = d.rsample((4,))
            self.assertTrue(bool((s >= 0).all().item()))
            self.assertTrue(np.isfinite(float(d.log_prob(t(1.5)).item())))

            # Verify submodule imports exist.
            import torch.distributions.cauchy as cauchy_mod
            import torch.distributions.laplace as laplace_mod
            self.assertIs(cauchy_mod.Cauchy, D.Cauchy)
            self.assertIs(laplace_mod.Laplace, D.Laplace)


if __name__ == "__main__":
    unittest.main()
