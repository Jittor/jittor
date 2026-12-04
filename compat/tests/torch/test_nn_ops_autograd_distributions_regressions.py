"""Regression tests for NN modules/containers, losses/interpolate, tensor ops, autograd, linalg, and distributions."""

import math
import unittest

import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import (
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
    TransformedDistribution,
)
from torch.distributions.transforms import AffineTransform
from torch.utils.data import WeightedRandomSampler

_DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


class TestNnModulesContainersAndInitRegressions(unittest.TestCase):
    def test_module_list_delete_then_append_preserves_survivor(self):
        survivor = nn.ReLU()
        layers = nn.ModuleList([nn.Identity(), survivor])
        del layers[0]
        added = nn.Sigmoid()
        layers.append(added)
        self.assertEqual(len(layers), 2)
        self.assertIs(layers[0], survivor)
        self.assertIs(layers[1], added)
        self.assertEqual(list(layers.layers.keys()), ["0", "1"])

    def test_spectral_norm_registers_weight_orig_and_preserves_device(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                layer = nn.Linear(4, 3, bias=False).to(dev)
                layer = nn.utils.spectral_norm(layer)
                params = dict(layer.named_parameters())
                sd = layer.state_dict()
                self.assertIn("weight_orig", params)
                self.assertIn("weight_orig", sd)
                self.assertEqual(layer.weight_u.device.type, dev)
                self.assertEqual(layer.weight_v.device.type, dev)
                x = torch.randn(2, 4, device=dev)
                y = layer(x)
                y.sum().backward()
                self.assertIsNotNone(layer.weight_orig.grad)

    def test_orthogonal_init_supports_wide_and_tall_matrices(self):
        for dev in _DEVICES:
            for shape in ((3, 8), (8, 3), (4, 4)):
                with self.subTest(device=dev, shape=shape):
                    w = torch.empty(*shape, device=dev, dtype=torch.float32)
                    nn.init.orthogonal_(w, gain=1.0)
                    self.assertEqual(w.device.type, dev)
                    if shape[0] <= shape[1]:
                        prod = w @ w.T
                        eye = torch.eye(shape[0], device=dev)
                    else:
                        prod = w.T @ w
                        eye = torch.eye(shape[1], device=dev)
                    self.assertLess(float((prod - eye).abs().max().item()), 1e-4)

    def test_module_apply_returns_self_and_visits_children_first(self):
        child = nn.Linear(2, 2)
        model = nn.Sequential(child)
        seen = []
        ret = model.apply(seen.append)
        self.assertIs(ret, model)
        self.assertEqual(seen, [child, model])

    def test_module_type_casts_parameters_and_buffers(self):
        model = nn.Linear(2, 2)
        model.register_buffer("buf", torch.ones(2, dtype=torch.float32))
        out = model.type(torch.DoubleTensor)
        self.assertIs(out, model)
        self.assertEqual(model.weight.dtype, torch.float64)
        self.assertEqual(model.buf.dtype, torch.float64)

    def test_functional_upsample_supports_scale_factor(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.ones(1, 1, 2, 2, device=dev)
                y = F.upsample(x, scale_factor=2)
                self.assertEqual(tuple(y.shape), (1, 1, 4, 4))

    def test_functional_fold_accepts_int_output_size(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.ones(1, 4, 1, device=dev)
                y = F.fold(x, output_size=2, kernel_size=2)
                self.assertEqual(tuple(y.shape), (1, 1, 2, 2))

    def test_fold_and_unfold_unbatched_inputs_and_bool_fold(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                cols = torch.ones(4, 4, device=dev, requires_grad=True)
                y_f = F.fold(cols, output_size=(3, 3), kernel_size=2)
                self.assertEqual(tuple(y_f.shape), (1, 3, 3))
                self.assertEqual(y_f.tolist(), [[[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]])
                g_f, = torch.autograd.grad(y_f.sum(), cols)
                self.assertEqual(tuple(g_f.shape), (4, 4))
                self.assertEqual(g_f.tolist(), [[1.0] * 4 for _ in range(4)])

                y_m = nn.Fold(output_size=(3, 3), kernel_size=2)(cols)
                self.assertEqual(tuple(y_m.shape), (1, 3, 3))

                img = torch.arange(9, dtype=torch.float32, device=dev).reshape(1, 3, 3).requires_grad_()
                u_f = F.unfold(img, kernel_size=2)
                self.assertEqual(tuple(u_f.shape), (4, 4))
                self.assertEqual(
                    u_f.tolist(),
                    [[0.0, 1.0, 3.0, 4.0], [1.0, 2.0, 4.0, 5.0], [3.0, 4.0, 6.0, 7.0], [4.0, 5.0, 7.0, 8.0]],
                )
                g_u, = torch.autograd.grad(u_f.sum(), img)
                self.assertEqual(tuple(g_u.shape), (1, 3, 3))
                self.assertEqual(g_u.tolist(), [[[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]]])

                u_m = nn.Unfold(kernel_size=2)(img)
                self.assertEqual(tuple(u_m.shape), (4, 4))

                b = torch.tensor(
                    [[[True, False, False, True], [False, False, False, False],
                      [False, False, False, False], [True, False, False, False]]],
                    dtype=torch.bool,
                    device=dev,
                )
                yb = F.fold(b, output_size=(3, 3), kernel_size=2)
                self.assertEqual(yb.dtype, torch.bool)
                self.assertEqual(
                    yb.tolist(),
                    [[[[True, False, False], [False, True, False], [False, False, False]]]],
                )


class TestLossesSimilarityAndInterpolationRegressions(unittest.TestCase):
    def test_cross_entropy_second_derivative_hessian(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([[1.0, 0.0]], device=dev, requires_grad=True)
                target = torch.tensor([0], device=dev)
                loss = F.cross_entropy(x, target)
                g, = torch.autograd.grad(loss, x, create_graph=True)
                h, = torch.autograd.grad(g[0, 0], x)
                p0 = math.exp(1.0) / (math.exp(1.0) + 1.0)
                exp = [p0 * (1.0 - p0), -p0 * (1.0 - p0)]
                got = h.tolist()[0]
                for a, b in zip(got, exp):
                    self.assertAlmostEqual(a, b, places=4)

    def test_gaussian_nll_loss_broadcasts_per_example_var(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.zeros(2, 2, device=dev)
                var = torch.tensor([1.0, 4.0], device=dev)
                got = F.gaussian_nll_loss(x, x, var, reduction="none").tolist()
                l2 = math.log(2.0)
                self.assertAlmostEqual(got[0][0], 0.0, places=5)
                self.assertAlmostEqual(got[0][1], 0.0, places=5)
                self.assertAlmostEqual(got[1][0], l2, places=5)
                self.assertAlmostEqual(got[1][1], l2, places=5)

    def test_cosine_similarity_broadcasts_along_reduction_dim(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                a = torch.tensor([[1.0], [2.0]], device=dev)
                b = torch.tensor([[1.0, 1.0], [2.0, 2.0]], device=dev)
                got = F.cosine_similarity(a, b, dim=1).tolist()
                self.assertAlmostEqual(got[0], 1.0, places=5)
                self.assertAlmostEqual(got[1], 1.0, places=5)

    def test_interpolate_fractional_scale_factor_without_recompute(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.arange(3, dtype=torch.float32, device=dev).reshape(1, 1, 1, 3)
                y = F.interpolate(
                    x, scale_factor=1.6, mode="nearest", recompute_scale_factor=False
                )
                self.assertEqual(y.flatten().tolist(), [0.0, 0.0, 1.0, 1.0])


class TestTensorOpsIndexingAndArithmeticRegressions(unittest.TestCase):
    def test_repeat_interleave_output_size_preserves_grad(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([2.0, 3.0], device=dev, requires_grad=True)
                counts = torch.tensor([1, 2], device=dev)
                y = torch.repeat_interleave(x, counts, dim=0, output_size=3)
                g, = torch.autograd.grad(y.sum(), x)
                self.assertEqual(g.tolist(), [1.0, 2.0])

    def test_masked_scatter_broadcasts_input_and_mask(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([[10.0, 20.0, 30.0]], device=dev)
                mask = torch.tensor([[True, False, True], [False, True, False]], device=dev)
                source = torch.tensor([1.0, 2.0, 3.0], device=dev)
                out = x.masked_scatter(mask, source)
                self.assertEqual(out.tolist(), [[1.0, 20.0, 2.0], [10.0, 3.0, 30.0]])
                with self.assertRaises(RuntimeError):
                    x.clone().masked_scatter_(mask, source)

    def test_nansum_and_nanmean_preserve_infinities(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([float("nan"), float("inf"), 1.0], dtype=torch.float32, device=dev)
                s = torch.nansum(x).item()
                m = torch.nanmean(x).item()
                self.assertTrue(math.isinf(s) and s > 0)
                self.assertTrue(math.isinf(m) and m > 0)

    def test_histc_constant_tensor_auto_bounds(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                out = torch.histc(torch.zeros(4, device=dev), bins=4)
                self.assertEqual(out.tolist(), [0.0, 0.0, 4.0, 0.0])

    def test_bincount_weighted_uses_floating_accumulator_and_input_device(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                labels = torch.zeros(200, dtype=torch.long, device=dev)
                weights = torch.ones(200, dtype=torch.int8, device=dev)
                res = torch.bincount(labels, weights=weights)
                self.assertEqual(res.device.type, dev)
                self.assertEqual(res.dtype, torch.float64)
                self.assertEqual(res.tolist(), [200.0])

    def test_where_three_arg_preserves_scalar_shape(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                loss = torch.tensor(2.0, device=dev)
                sel = torch.where(torch.isfinite(loss), loss, torch.zeros_like(loss))
                self.assertEqual(tuple(sel.shape), ())
                self.assertAlmostEqual(sel.item(), 2.0, places=5)

    def test_fill_bool_with_int_preserves_bool_dtype(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                mask = torch.zeros(3, dtype=torch.bool, device=dev)
                mask.fill_(1)
                self.assertEqual(mask.dtype, torch.bool)
                self.assertEqual(mask.tolist(), [True, True, True])

    def test_inplace_add_sub_mixed_dtype_promotes_before_alpha_scale(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                out = torch.zeros(1, dtype=torch.float32, device=dev)
                src = torch.tensor([60000.0], dtype=torch.float16, device=dev)
                out.add_(src, alpha=2)
                self.assertAlmostEqual(out.item(), 120000.0, places=1)
                out.sub_(src, alpha=2)
                self.assertAlmostEqual(out.item(), 0.0, places=1)

    def test_index_fill_normalizes_negative_indices_on_input_device(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.zeros(4, device=dev)
                x.index_fill_(0, torch.tensor([-1], device=dev), 1.0)
                self.assertEqual(x.tolist(), [0.0, 0.0, 0.0, 1.0])


class TestAutogradAndLinalgRegressions(unittest.TestCase):
    def test_inference_mode_false_preserves_gradients(self):
        x = torch.tensor([2.0], requires_grad=True)
        with torch.inference_mode(False):
            y = x * x
            self.assertTrue(y.requires_grad)
        with torch.inference_mode(True):
            z = x * x
            self.assertFalse(z.requires_grad)

    def test_function_mark_non_differentiable(self):
        seen_grad_mag = []

        class WithMagnitude(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                magnitude = x.abs()
                ctx.mark_non_differentiable(magnitude)
                return x.clone(), magnitude

            @staticmethod
            def backward(ctx, grad_x, grad_magnitude):
                seen_grad_mag.append(grad_magnitude)
                return grad_x

        x = torch.ones(2, requires_grad=True)
        y, magnitude = WithMagnitude.apply(x)
        self.assertTrue(y.requires_grad)
        self.assertFalse(magnitude.requires_grad)
        y.sum().backward()
        self.assertEqual(x.grad.tolist(), [1.0, 1.0])
        self.assertEqual(seen_grad_mag, [None])

    def test_gradcheck_skips_non_differentiable_auxiliary_outputs(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([-1.0, 2.0], dtype=torch.float64, device=dev, requires_grad=True)
                self.assertTrue(torch.autograd.gradcheck(lambda t: (t.square(), t > 0), (x,)))

    def test_linalg_pinv_uses_dtype_relative_cutoff(self):
        try:
            import cupy  # noqa: F401
            pinv_devs = _DEVICES
        except ImportError:
            pinv_devs = ("cpu",)
        for dev in pinv_devs:
            with self.subTest(device=dev):
                a = torch.tensor([[1.0, 0.0], [0.0, 1e-8]], dtype=torch.float32, device=dev)
                self.assertEqual(torch.linalg.pinv(a)[1, 1].item(), 0.0)
                ac = a.to(torch.complex64)
                self.assertEqual(abs(torch.linalg.pinv(ac)[1, 1].item()), 0.0)

    def test_linalg_eig_backward_eigenvalues_and_eigenvectors(self):
        # General eig uses host LAPACK via numpy_code (CPU-only without CuPy).
        dev = "cpu"
        a = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64, device=dev, requires_grad=True)
        evals, _ = torch.linalg.eig(a)
        evals.real.sum().backward()
        self.assertTrue(torch.allclose(a.grad, torch.eye(2, dtype=torch.float64, device=dev), atol=1e-5))

        # Individual eigenvalue derivative: d(lambda_0)/dA = [[1, 0], [-1, 0]]
        a2 = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64, device=dev, requires_grad=True)
        w2, _ = torch.linalg.eig(a2)
        idx = 0 if abs(w2[0].real.item() - 2.0) < abs(w2[1].real.item() - 2.0) else 1
        w2[idx].real.backward()
        expected = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64, device=dev)
        self.assertTrue(torch.allclose(a2.grad, expected, atol=1e-5))


class TestDistributionsAndSamplerRegressions(unittest.TestCase):
    def test_student_t_sample_depends_on_df_and_rsample_differentiates_df(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                torch.manual_seed(17)
                a = StudentT(torch.tensor(1.0, device=dev)).sample((16,)).tolist()
                torch.manual_seed(17)
                b = StudentT(torch.tensor(30.0, device=dev)).sample((16,)).tolist()
                self.assertNotEqual(a, b)

                df = torch.tensor(3.0, device=dev, requires_grad=True)
                s = StudentT(df).rsample((8,))
                g, = torch.autograd.grad(s.pow(2).mean(), df)
                self.assertTrue(math.isfinite(g.item()))
                self.assertNotEqual(g.item(), 0.0)

    def test_normal_preserves_singleton_batch_axis(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                dist = Normal(torch.zeros(1, device=dev), torch.ones(1, device=dev))
                self.assertEqual(tuple(dist.batch_shape), (1,))
                self.assertEqual(tuple(dist.rsample((8,)).shape), (8, 1))
                # 0-D scalar parameters still yield empty batch_shape ()
                scalar_dist = Normal(torch.tensor(0.0, device=dev), torch.tensor(1.0, device=dev))
                self.assertEqual(tuple(scalar_dist.batch_shape), ())
                self.assertEqual(tuple(scalar_dist.rsample((8,)).shape), (8,))

    def test_multivariate_normal_supports_batched_covariance(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                loc = torch.zeros(2, 2, device=dev)
                cov = torch.stack([torch.eye(2, device=dev), 2.0 * torch.eye(2, device=dev)])
                dist = MultivariateNormal(loc, covariance_matrix=cov)
                self.assertEqual(tuple(dist.batch_shape), (2,))
                self.assertEqual(tuple(dist.event_shape), (2,))
                lp = dist.log_prob(loc)
                self.assertEqual(tuple(lp.shape), (2,))
                # At loc, log_prob = -0.5 * (2*log(2*pi) + log|cov|)
                self.assertAlmostEqual(lp[0].item(), -math.log(2.0 * math.pi), places=4)
                self.assertAlmostEqual(lp[1].item(), -math.log(2.0 * math.pi) - math.log(2.0), places=4)
                samp = dist.rsample((4,))
                self.assertEqual(tuple(samp.shape), (4, 2, 2))
                self.assertEqual(dist.variance.tolist(), [[1.0, 1.0], [2.0, 2.0]])

    def test_transformed_distribution_honors_transform_event_dim(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                base = Normal(torch.zeros(2, device=dev), torch.ones(2, device=dev))
                transform = AffineTransform(0.0, torch.tensor([2.0, 3.0], device=dev), event_dim=1)
                dist = TransformedDistribution(base, transform)
                self.assertEqual(tuple(dist.batch_shape), ())
                self.assertEqual(tuple(dist.event_shape), (2,))
                lp = dist.log_prob(torch.zeros(2, device=dev))
                self.assertEqual(lp.ndim, 0)
                expected = -math.log(2.0 * math.pi) - math.log(6.0)
                self.assertAlmostEqual(lp.item(), expected, places=4)

    def test_poisson_log_prob_zero_at_zero_rate(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                dist = Poisson(torch.tensor([0.0, 2.0], device=dev))
                got = dist.log_prob(torch.zeros(2, device=dev)).tolist()
                self.assertAlmostEqual(got[0], 0.0, places=5)
                self.assertAlmostEqual(got[1], -2.0, places=5)

    def test_weighted_random_sampler_advances_and_reproduces_with_generator(self):
        gen1 = torch.Generator().manual_seed(7)
        before = gen1.get_state().tolist()
        draws1 = list(WeightedRandomSampler([1.0, 2.0, 3.0], 8, generator=gen1))
        after = gen1.get_state().tolist()
        self.assertNotEqual(after, before)

        gen2 = torch.Generator().manual_seed(7)
        draws2 = list(WeightedRandomSampler([1.0, 2.0, 3.0], 8, generator=gen2))
        self.assertEqual(draws1, draws2)


if __name__ == "__main__":
    unittest.main()
