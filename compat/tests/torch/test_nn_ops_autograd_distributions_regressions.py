"""Regression tests for NN modules/containers, losses/interpolate, tensor ops, autograd, linalg, and distributions."""

import math
import unittest
from unittest import mock

import jittor as jt
from jittor.linalg.complex import complex_pinv
from jittor.nn import ComplexNumber
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import (
    Independent,
    MultivariateNormal,
    Normal,
    Poisson,
    StudentT,
    TransformedDistribution,
)
from torch.distributions.transforms import AffineTransform, ComposeTransform, CorrCholeskyTransform
from torch.utils.data import WeightedRandomSampler

from tests._helpers.cupy_bridge import cuda_numpy_code_available

_DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)
_NUMPY_CODE_DEVICES = ("cpu", "cuda") if (jt.has_cuda and cuda_numpy_code_available()) else ("cpu",)


def _cuda_eig_supported():
    if not (jt.has_cuda and cuda_numpy_code_available()):
        return False
    import cupy
    if not hasattr(cupy.linalg, "eig"):
        return False
    try:
        cupy.linalg.eig(cupy.eye(2, dtype=cupy.complex128))
        return True
    except (RuntimeError, NotImplementedError) as exc:
        if "geev" in str(exc).lower():
            return False
        raise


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

    def test_spectral_norm_preserves_param_identity_eval_and_conv_transpose_dim(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                layer = nn.Linear(4, 3, bias=False).to(dev)
                orig_param = layer.weight
                opt = torch.optim.SGD(layer.parameters(), lr=0.1)
                layer = nn.utils.spectral_norm(layer)

                # Original parameter object stays registered so pre-created optimizer remains bound.
                self.assertIs(layer.weight_orig, orig_param)
                params = dict(layer.named_parameters())
                sd = layer.state_dict()
                self.assertIn("weight_orig", params)
                self.assertIn("weight_orig", sd)
                self.assertEqual(layer.weight_u.device.type, dev)
                self.assertEqual(layer.weight_v.device.type, dev)

                # Eval mode must not update u / v buffers.
                layer.eval()
                u_before = layer.weight_u.clone()
                v_before = layer.weight_v.clone()
                _ = layer(torch.randn(2, 4, device=dev))
                self.assertTrue(torch.allclose(layer.weight_u, u_before))
                self.assertTrue(torch.allclose(layer.weight_v, v_before))

                # Training mode with two forwards + backward + pre-created optimizer step.
                layer.train()
                before_step = layer.weight_orig.detach().clone()
                x1 = torch.randn(2, 4, device=dev)
                x2 = torch.randn(2, 4, device=dev)
                y1 = layer(x1)
                y2 = layer(x2)
                (y1.sum() + y2.sum()).backward()
                self.assertIsNotNone(layer.weight_orig.grad)
                opt.step()
                self.assertFalse(torch.allclose(layer.weight_orig.detach(), before_step))

                # ConvTranspose defaults to dim=1.
                deconv = nn.ConvTranspose2d(3, 5, kernel_size=2, bias=False).to(dev)
                deconv = nn.utils.spectral_norm(deconv)
                self.assertEqual(tuple(deconv.weight_u.shape), (5,))
                self.assertEqual(tuple(deconv.weight_v.shape), (3 * 2 * 2,))

    def test_orthogonal_init_supports_wide_tall_float64_and_empty_tensors(self):
        for dev in _DEVICES:
            for shape in ((3, 8), (8, 3), (4, 4)):
                for dtype, tol in ((torch.float32, 1e-4), (torch.float64, 1e-11)):
                    with self.subTest(device=dev, shape=shape, dtype=dtype):
                        w = torch.empty(*shape, device=dev, dtype=dtype)
                        nn.init.orthogonal_(w, gain=1.0)
                        self.assertEqual(w.device.type, dev)
                        self.assertEqual(w.dtype, dtype)
                        if shape[0] <= shape[1]:
                            prod = w @ w.T
                            eye = torch.eye(shape[0], device=dev, dtype=dtype)
                        else:
                            prod = w.T @ w
                            eye = torch.eye(shape[1], device=dev, dtype=dtype)
                        self.assertLess(float((prod - eye).abs().max().item()), tol)

            for empty_shape in ((0, 4), (4, 0)):
                with self.subTest(device=dev, shape=empty_shape):
                    w = torch.empty(*empty_shape, device=dev, dtype=torch.float32)
                    ret = nn.init.orthogonal_(w)
                    self.assertIs(ret, w)
                    self.assertEqual(tuple(w.shape), empty_shape)

    def test_module_apply_returns_self_and_visits_children_first(self):
        child = nn.Linear(2, 2)
        model = nn.Sequential(child)
        seen = []
        ret = model.apply(seen.append)
        self.assertIs(ret, model)
        self.assertEqual(seen, [child, model])

    def test_tensor_and_module_type_casts_and_migrates_devices(self):
        t_cpu = torch.ones(2, dtype=torch.float32, device="cpu")
        self.assertEqual(t_cpu.type(), "torch.FloatTensor")
        t_cpu_d = t_cpu.type("torch.DoubleTensor")
        self.assertEqual(t_cpu_d.dtype, torch.float64)
        self.assertEqual(t_cpu_d.device.type, "cpu")

        model = nn.Linear(2, 2)
        model.register_buffer("buf", torch.ones(2, dtype=torch.float32))
        out = model.type(torch.DoubleTensor)
        self.assertIs(out, model)
        self.assertEqual(model.weight.dtype, torch.float64)
        self.assertEqual(model.buf.dtype, torch.float64)
        self.assertEqual(model.weight.device.type, "cpu")
        self.assertEqual(model.buf.device.type, "cpu")

        if jt.has_cuda:
            t_cuda = t_cpu.type("torch.cuda.DoubleTensor")
            self.assertEqual(t_cuda.device.type, "cuda")
            self.assertEqual(t_cuda.dtype, torch.float64)
            self.assertEqual(t_cuda.type(), "torch.cuda.DoubleTensor")

            t_cuda2 = t_cpu.type(torch.cuda.FloatTensor)
            self.assertEqual(t_cuda2.device.type, "cuda")
            self.assertEqual(t_cuda2.dtype, torch.float32)
            self.assertEqual(t_cuda2.type(), "torch.cuda.FloatTensor")

            # CUDA -> CPU migration via CPU type name and typed tensor class.
            t_back_str = t_cuda.type("torch.DoubleTensor")
            self.assertEqual(t_back_str.device.type, "cpu")
            self.assertEqual(t_back_str.dtype, torch.float64)
            t_back_cls = t_cuda.type(torch.FloatTensor)
            self.assertEqual(t_back_cls.device.type, "cpu")
            self.assertEqual(t_back_cls.dtype, torch.float32)

            # Module.type CPU <-> CUDA migration.
            model.type("torch.cuda.FloatTensor")
            self.assertEqual(model.weight.device.type, "cuda")
            self.assertEqual(model.weight.dtype, torch.float32)
            self.assertEqual(model.buf.device.type, "cuda")
            self.assertEqual(model.buf.dtype, torch.float32)

            model.type(torch.DoubleTensor)
            self.assertEqual(model.weight.device.type, "cpu")
            self.assertEqual(model.weight.dtype, torch.float64)

            # Same-device CUDA type cast must not unconditionally call `.cuda()` (which
            # would relocate tensors on non-default CUDA devices like cuda:1 -> cuda:0).
            with mock.patch.object(
                type(t_cuda), "cuda",
                side_effect=AssertionError("same-device CUDA type cast must not call .cuda()"),
            ):
                cast_str = t_cuda.type("torch.cuda.FloatTensor")
                cast_cls = t_cuda.type(torch.cuda.FloatTensor)
            self.assertEqual(cast_str.device.type, "cuda")
            self.assertEqual(cast_str.dtype, torch.float32)
            self.assertEqual(cast_cls.device.type, "cuda")
            self.assertEqual(cast_cls.dtype, torch.float32)
            if torch.cuda.device_count() >= 2:
                dev1 = torch.device("cuda:1")
                t_dev1 = torch.ones(2, dtype=torch.float32, device=dev1)
                self.assertEqual(t_dev1.type("torch.cuda.DoubleTensor").device, dev1)
                self.assertEqual(t_dev1.type(torch.cuda.DoubleTensor).device, dev1)
            self.assertEqual(model.buf.device.type, "cpu")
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
    def test_repeat_interleave_output_size_async_grad_and_zero_repeats(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([2.0, 3.0], device=dev, requires_grad=True)
                counts = torch.tensor([1, 2], device=dev)
                if dev == "cuda":
                    # Training-mode CUDA repeat_interleave with output_size must stay
                    # lazy at Python call time (no host .tolist()/.numpy()/.item() sync).
                    with (
                        mock.patch.object(type(counts), "tolist", side_effect=AssertionError("unexpected host .tolist()")),
                        mock.patch.object(type(counts), "numpy", side_effect=AssertionError("unexpected host .numpy()")),
                        mock.patch.object(type(counts), "item", side_effect=AssertionError("unexpected host .item()")),
                    ):
                        y = torch.repeat_interleave(x, counts, dim=0, output_size=3)
                else:
                    y = torch.repeat_interleave(x, counts, dim=0, output_size=3)
                self.assertEqual(y.tolist(), [2.0, 3.0, 3.0])
                g, = torch.autograd.grad(y.sum(), x)
                self.assertEqual(g.tolist(), [1.0, 2.0])

                # Captured step and actual replay validate repeat_interleave across all 3 CUDA paths
                # (direct dim0 kernel, index kernel with grad, and zero-length anchor).
                if dev == "cuda":
                    cap_x = torch.tensor([2.0, 3.0], device="cuda")
                    cap_c = torch.tensor([1, 2], device="cuda")
                    cap_fn = jt.capture_step(lambda a, c: torch.repeat_interleave(a, c, dim=0, output_size=3))
                    for _ in range(5):
                        self.assertEqual(cap_fn(cap_x, cap_c).tolist(), [2.0, 3.0, 3.0])
                    self.assertGreaterEqual(cap_fn.stats["captured"], 1)
                    self.assertGreaterEqual(cap_fn.stats["replayed"], 3)
                    self.assertIn("repeat_interleave", cap_fn._graph_refused or "")
                    with self.assertRaises(RuntimeError):
                        _ = cap_fn(cap_x, torch.tensor([1, 1], device="cuda")).tolist()

                    # Index kernel path (requires_grad=True) capture + replay validation
                    cap_xg = torch.tensor([2.0, 3.0], device="cuda", requires_grad=True)
                    cap_idx_fn = jt.capture_step(lambda a, c: torch.repeat_interleave(a, c, dim=0, output_size=3))
                    for _ in range(5):
                        self.assertEqual(cap_idx_fn(cap_xg, cap_c).tolist(), [2.0, 3.0, 3.0])
                    self.assertGreaterEqual(cap_idx_fn.stats["captured"], 1)
                    self.assertGreaterEqual(cap_idx_fn.stats["replayed"], 3)
                    self.assertIn("repeat_interleave", cap_idx_fn._graph_refused or "")
                    with self.assertRaises(RuntimeError):
                        _ = cap_idx_fn(cap_xg, torch.tensor([1, 1], device="cuda")).tolist()

                    # Zero-length anchor path capture + replay validation
                    cap_z_ok = torch.tensor([0, 0], device="cuda")
                    cap_z_fn = jt.capture_step(lambda a, c: torch.repeat_interleave(a, c, dim=0, output_size=0))
                    for _ in range(5):
                        self.assertEqual(cap_z_fn(cap_x, cap_z_ok).tolist(), [])
                    self.assertGreaterEqual(cap_z_fn.stats["captured"], 1)
                    self.assertGreaterEqual(cap_z_fn.stats["replayed"], 3)
                    self.assertIn("repeat_interleave", cap_z_fn._graph_refused or "")
                    with self.assertRaises(RuntimeError):
                        _ = cap_z_fn(cap_x, torch.tensor([1, 0], device="cuda")).tolist()

                # Non-zero dim with output_size on CUDA/CPU.
                x2 = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=dev, requires_grad=True)
                y2 = torch.repeat_interleave(x2, counts, dim=1, output_size=3)
                self.assertEqual(y2.tolist(), [[1.0, 2.0, 2.0], [3.0, 4.0, 4.0]])
                g2, = torch.autograd.grad(y2.sum(), x2)
                self.assertEqual(g2.tolist(), [[1.0, 2.0], [1.0, 2.0]])

                # All-zero repeats must preserve autograd graph (not detached constant).
                zero_counts = torch.tensor([0, 0], device=dev)
                for osz in (None, 0):
                    xz = torch.tensor([2.0, 3.0], device=dev, requires_grad=True)
                    yz = torch.repeat_interleave(xz, zero_counts, dim=0, output_size=osz)
                    self.assertEqual(tuple(yz.shape), (0,))
                    self.assertTrue(yz.requires_grad)
                    gz, = torch.autograd.grad(yz.sum(), xz)
                    self.assertEqual(gz.tolist(), [0.0, 0.0])

                # Negative output_size and mismatched output_size / negative repeats are rejected on every device.
                with self.assertRaises(RuntimeError):
                    torch.repeat_interleave(x, counts, dim=0, output_size=-1)
                for bad_size in (0, 2, 5):
                    with self.assertRaises(RuntimeError):
                        _ = torch.repeat_interleave(x, counts, dim=0, output_size=bad_size).tolist()
                    with self.assertRaises(RuntimeError):
                        _ = torch.repeat_interleave(x.detach(), counts, dim=0, output_size=bad_size).tolist()
                with self.assertRaises(RuntimeError):
                    _ = torch.repeat_interleave(x.detach(), torch.tensor([-1, 2], device=dev), dim=0, output_size=1).tolist()
                with self.assertRaises(RuntimeError):
                    _ = torch.repeat_interleave(x, torch.tensor([-1, 2], device=dev), dim=0, output_size=1).tolist()

        # Mismatched output_size is rejected for scalar int repeats too.
        x_cpu = torch.tensor([2.0, 3.0], device="cpu")
        with self.assertRaises(RuntimeError):
            torch.repeat_interleave(x_cpu, 2, dim=0, output_size=5)

    def test_masked_scatter_broadcasts_and_validates_dtypes_and_inplace_shape(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([[10.0, 20.0, 30.0]], device=dev)
                mask = torch.tensor([[True, False, True], [False, True, False]], device=dev)
                source = torch.tensor([1.0, 2.0, 3.0], device=dev)
                out = x.masked_scatter(mask, source)
                self.assertEqual(out.tolist(), [[1.0, 20.0, 2.0], [10.0, 3.0, 30.0]])

                # In-place broadcast expansion must fail before mask readback / source count check.
                with self.assertRaisesRegex(RuntimeError, "expanded size"):
                    x.clone().masked_scatter_(mask, torch.empty(0, dtype=torch.float32, device=dev))

                # Invalid mask dtype (float32 / int64) and mismatched source dtype must be rejected.
                bad_mask = torch.tensor([[1.0, 0.0, 1.0]], dtype=torch.float32, device=dev)
                with self.assertRaises(RuntimeError):
                    x.masked_scatter(bad_mask, source)
                with self.assertRaises(RuntimeError):
                    x.clone().masked_scatter_(bad_mask, source)

                bad_src = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, device=dev)
                valid_mask = torch.tensor([[True, False, True]], device=dev)
                with self.assertRaises(RuntimeError):
                    x.masked_scatter(valid_mask, bad_src)
                with self.assertRaises(RuntimeError):
                    x.clone().masked_scatter_(valid_mask, bad_src)

                # CUDA rejects uint8 masks (bool only); CPU preserves uint8 compat.
                u8_mask = torch.tensor([[1, 0, 1]], dtype=torch.uint8, device=dev)
                if dev == "cuda":
                    with self.assertRaises(RuntimeError):
                        x.masked_scatter(u8_mask, source)
                    with self.assertRaises(RuntimeError):
                        x.clone().masked_scatter_(u8_mask, source)
                else:
                    self.assertEqual(x.masked_scatter(u8_mask, source).tolist(), [[1.0, 20.0, 2.0]])

    def test_nansum_and_nanmean_preserve_infinities_and_fp16_accumulation(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([float("nan"), float("inf"), 1.0], dtype=torch.float32, device=dev)
                s = torch.nansum(x).item()
                m = torch.nanmean(x).item()
                self.assertTrue(math.isinf(s) and s > 0)
                self.assertTrue(math.isinf(m) and m > 0)

                # 70,000 float16 elements would overflow a float16 count (> 65504).
                big_fp16 = torch.full((70000,), 0.25, dtype=torch.float16, device=dev)
                m16 = torch.nanmean(big_fp16)
                self.assertEqual(m16.dtype, torch.float16)
                self.assertAlmostEqual(float(m16.item()), 0.25, places=3)

    def test_histc_constant_tensor_and_equal_nonzero_bounds(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                out = torch.histc(torch.zeros(4, device=dev), bins=4)
                self.assertEqual(out.tolist(), [0.0, 0.0, 4.0, 0.0])

                # Explicit equal non-zero bounds trigger auto-range inference.
                out_eq_const = torch.histc(torch.full((4,), 5.0, device=dev), bins=4, min=2.0, max=2.0)
                self.assertEqual(out_eq_const.tolist(), [0.0, 0.0, 4.0, 0.0])
                out_eq_range = torch.histc(torch.tensor([1.0, 2.0, 3.0], device=dev), bins=2, min=2.0, max=2.0)
                self.assertEqual(out_eq_range.tolist(), [1.0, 2.0])

                with self.assertRaises(ValueError):
                    torch.histc(torch.tensor([1.0, 2.0], device=dev), bins=4, min=3.0, max=1.0)

    def test_bincount_weighted_empty_dtype_and_validation(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                labels = torch.zeros(200, dtype=torch.long, device=dev)
                weights = torch.ones(200, dtype=torch.int8, device=dev)
                res = torch.bincount(labels, weights=weights)
                self.assertEqual(res.device.type, dev)
                self.assertEqual(res.dtype, torch.float64)
                self.assertEqual(res.tolist(), [200.0])

                # Empty weighted bincount returns int64 zeros of length minlength.
                empty_in = torch.empty(0, dtype=torch.long, device=dev)
                empty_w = torch.empty(0, dtype=torch.float32, device=dev)
                empty_res = torch.bincount(empty_in, weights=empty_w, minlength=3)
                self.assertEqual(empty_res.device.type, dev)
                self.assertEqual(empty_res.dtype, torch.int64)
                self.assertEqual(empty_res.tolist(), [0, 0, 0])

                # Validation checks: 1-D non-negative integral input, matching weights, minlength >= 0.
                with self.assertRaises(RuntimeError):
                    torch.bincount(torch.zeros((2, 2), dtype=torch.long, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.bincount(torch.tensor([0.0, 1.0], dtype=torch.float32, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.bincount(torch.tensor([-1, 0], dtype=torch.long, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.bincount(torch.tensor([0, 1], dtype=torch.long, device=dev),
                                   weights=torch.ones(3, device=dev))
                with self.assertRaises(RuntimeError):
                    torch.bincount(torch.tensor([0, 1], dtype=torch.long, device=dev), minlength=-1)
                with self.assertRaises(TypeError):
                    torch.bincount(torch.tensor([0, 1], dtype=torch.long, device=dev), minlength=-0.5)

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

    def test_index_fill_normalizes_negative_indices_and_rejects_oob(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.zeros(4, device=dev)
                x.index_fill_(0, torch.tensor([-1], device=dev), 1.0)
                self.assertEqual(x.tolist(), [0.0, 0.0, 0.0, 1.0])

                # Reject out-of-range dim (no modulo wrap) and out-of-range indices (-size-1, size).
                with self.assertRaises(IndexError):
                    x.index_fill(1, torch.tensor([0], device=dev), 2.0)
                with self.assertRaises(IndexError):
                    x.index_fill(-2, torch.tensor([0], device=dev), 2.0)
                with self.assertRaises(IndexError):
                    x.index_fill(0, torch.tensor([-5], device=dev), 2.0)
                with self.assertRaises(IndexError):
                    x.index_fill(0, torch.tensor([4], device=dev), 2.0)


class TestAutogradAndLinalgRegressions(unittest.TestCase):
    def test_inference_mode_false_enables_grad_even_when_nested(self):
        x = torch.tensor([2.0], requires_grad=True)
        with torch.inference_mode(False):
            self.assertTrue(torch.is_grad_enabled())
            y = x * x
            self.assertTrue(y.requires_grad)
        with torch.inference_mode(True):
            self.assertFalse(torch.is_grad_enabled())
            z = x * x
            self.assertFalse(z.requires_grad)
            with torch.inference_mode(False):
                self.assertTrue(torch.is_grad_enabled())
                y_in = x * x
                self.assertTrue(y_in.requires_grad)
        with torch.no_grad():
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(torch.is_inference_mode_enabled())
            with torch.inference_mode(False):
                self.assertTrue(torch.is_grad_enabled())
                self.assertFalse(torch.is_inference_mode_enabled())
                y_ng = x * x
                self.assertTrue(y_ng.requires_grad)

    def test_inference_mode_state_is_distinct_from_no_grad_and_thread_isolated(self):
        import threading

        def state():
            return (torch.is_grad_enabled(), torch.is_inference_mode_enabled())

        self.assertEqual(state(), (True, False))
        with torch.no_grad():
            self.assertEqual(state(), (False, False))
            with torch.inference_mode(True):
                self.assertEqual(state(), (False, True))
            self.assertEqual(state(), (False, False))

        with torch.inference_mode(True):
            self.assertEqual(state(), (False, True))
            with torch.enable_grad():
                self.assertEqual(state(), (True, True))
            self.assertEqual(state(), (False, True))
            with torch.set_grad_enabled(True):
                self.assertEqual(state(), (True, True))
            self.assertEqual(state(), (False, True))
            with torch.inference_mode(False):
                self.assertEqual(state(), (True, False))
                with torch.no_grad():
                    self.assertEqual(state(), (False, False))
                self.assertEqual(state(), (True, False))
            self.assertEqual(state(), (False, True))
        self.assertEqual(state(), (True, False))

        # Exception unwinding restores both flags.
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with torch.no_grad():
                with torch.inference_mode():
                    self.assertEqual(state(), (False, True))
                    raise RuntimeError("boom")
        self.assertEqual(state(), (True, False))

        # Decorator, generator, method, and kwarg fallback reentrancy all update inference_mode.
        @torch.inference_mode
        def bare_fn():
            return state()

        @torch.inference_mode()
        def called_fn():
            return state()

        @torch.inference_mode(False)
        def disabled_fn():
            return state()

        @torch.inference_mode()
        def gen_fn():
            yield state()
            yield state()

        class _Holder:
            @torch.inference_mode
            def check(self):
                return state()

        self.assertEqual(bare_fn(), (False, True))
        self.assertEqual(called_fn(), (False, True))
        with torch.inference_mode():
            self.assertEqual(disabled_fn(), (True, False))
            self.assertEqual(state(), (False, True))
        self.assertEqual(list(gen_fn()), [(False, True), (False, True)])
        self.assertEqual(_Holder().check(), (False, True))

        reentrant_ctx = torch.inference_mode(mode=True)
        with reentrant_ctx:
            self.assertEqual(state(), (False, True))
            with reentrant_ctx:
                self.assertEqual(state(), (False, True))
            self.assertEqual(state(), (False, True))
        self.assertEqual(state(), (True, False))

        # Bare set_grad_enabled() inside fallback inference_mode must still restore
        # entry grad state on both normal and exceptional exit, even when entry
        # already matched the target mode.
        with torch.inference_mode(mode=False):
            torch.set_grad_enabled(False)
            self.assertEqual(state(), (False, False))
        self.assertEqual(state(), (True, False))

        with self.assertRaisesRegex(RuntimeError, "restore-check"):
            with torch.inference_mode(mode=False):
                torch.set_grad_enabled(False)
                raise RuntimeError("restore-check")
        self.assertEqual(state(), (True, False))

        with torch.no_grad():
            with torch.inference_mode(mode=True):
                torch.set_grad_enabled(True)
                self.assertEqual(state(), (True, True))
            self.assertEqual(state(), (False, False))
        self.assertEqual(state(), (True, False))

        # Thread isolation for both fast C++ ctx and a single SHARED fallback ctx
        # entered concurrently on first use (verifies no lazy-init race).
        barrier = threading.Barrier(2, timeout=5.0)
        other_states = []
        worker_errors = []

        def worker():
            try:
                barrier.wait()
                other_states.append(state())
                with torch.inference_mode(mode=True):
                    other_states.append(state())
                other_states.append(state())
                barrier.wait()
            except BaseException as exc:
                worker_errors.append(exc)

        t = threading.Thread(target=worker)
        t.start()
        with torch.inference_mode():
            barrier.wait()
            self.assertEqual(state(), (False, True))
            barrier.wait()
        t.join(timeout=5.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(worker_errors, [])
        self.assertEqual(other_states, [(True, False), (False, True), (True, False)])
        self.assertEqual(state(), (True, False))

        shared_fallback = torch.inference_mode(mode=True)
        shared_barrier = threading.Barrier(2, timeout=5.0)
        shared_results = [None, None]
        shared_errors = []

        def shared_worker(slot):
            try:
                shared_barrier.wait()
                with shared_fallback:
                    inside = state()
                    shared_barrier.wait()
                shared_results[slot] = (inside, state())
            except BaseException as exc:
                shared_errors.append(exc)

        t0 = threading.Thread(target=shared_worker, args=(0,))
        t1 = threading.Thread(target=shared_worker, args=(1,))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        self.assertFalse(t0.is_alive() or t1.is_alive())
        self.assertEqual(shared_errors, [])
        self.assertEqual(shared_results, [((False, True), (True, False))] * 2)
        self.assertEqual(state(), (True, False))

    def test_function_mark_non_differentiable_materialization_and_alias(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                # Default materialize_grads=True passes zero tensor with matching shape/dtype/device.
                seen_default = []

                class DefaultMaterialize(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, x):
                        magnitude = x.abs().to(torch.float64)
                        ctx.mark_non_differentiable(magnitude)
                        return x.clone(), magnitude

                    @staticmethod
                    def backward(ctx, grad_x, grad_magnitude):
                        seen_default.append(grad_magnitude)
                        return grad_x

                x = torch.ones(2, dtype=torch.float32, device=dev, requires_grad=True)
                y, magnitude = DefaultMaterialize.apply(x)
                self.assertTrue(y.requires_grad)
                self.assertFalse(magnitude.requires_grad)
                y.sum().backward()
                self.assertEqual(x.grad.tolist(), [1.0, 1.0])
                self.assertEqual(len(seen_default), 1)
                g_mag = seen_default[0]
                self.assertIsNotNone(g_mag)
                self.assertEqual(tuple(g_mag.shape), (2,))
                self.assertEqual(g_mag.dtype, torch.float64)
                self.assertEqual(g_mag.device.type, dev)
                self.assertEqual(g_mag.tolist(), [0.0, 0.0])

                # set_materialize_grads(False) passes None for unused/non-differentiable outputs.
                seen_unmat = []

                class Unmaterialized(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, x):
                        ctx.set_materialize_grads(False)
                        magnitude = x.abs()
                        ctx.mark_non_differentiable(magnitude)
                        return x.clone(), magnitude

                    @staticmethod
                    def backward(ctx, grad_x, grad_magnitude):
                        seen_unmat.append(grad_magnitude)
                        return grad_x

                x2 = torch.ones(2, dtype=torch.float32, device=dev, requires_grad=True)
                y2, mag2 = Unmaterialized.apply(x2)
                self.assertFalse(mag2.requires_grad)
                y2.sum().backward()
                self.assertEqual(seen_unmat, [None])

                # Integer output marked non-differentiable still materializes int64 zero grad by default.
                seen_int = []

                class IntOutputMaterialize(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, x):
                        idx = torch.tensor([0, 1], dtype=torch.int64, device=x.device)
                        ctx.mark_non_differentiable(idx)
                        return x.clone(), idx

                    @staticmethod
                    def backward(ctx, grad_x, grad_idx):
                        seen_int.append(grad_idx)
                        return grad_x

                xi = torch.ones(2, dtype=torch.float32, device=dev, requires_grad=True)
                yi, idxi = IntOutputMaterialize.apply(xi)
                self.assertFalse(idxi.requires_grad)
                yi.sum().backward()
                self.assertEqual(len(seen_int), 1)
                self.assertIsNotNone(seen_int[0])
                self.assertEqual(seen_int[0].dtype, torch.int64)
                self.assertEqual(seen_int[0].device.type, dev)
                self.assertEqual(seen_int[0].tolist(), [0, 0])

                # Marking an external tensor must not mutate its requires_grad flag.
                ext = torch.tensor([3.0, 4.0], device=dev, requires_grad=True)

                class ExternalAlias(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, x):
                        ctx.mark_non_differentiable(ext)
                        return x * 2.0, ext

                    @staticmethod
                    def backward(ctx, grad_x, grad_ext):
                        return grad_x * 2.0

                x3 = torch.ones(2, device=dev, requires_grad=True)
                y3, out_ext = ExternalAlias.apply(x3)
                self.assertFalse(out_ext.requires_grad)
                self.assertTrue(ext.requires_grad)
                y3.sum().backward()
                self.assertEqual(x3.grad.tolist(), [2.0, 2.0])
                (ext * 5.0).sum().backward()
                self.assertEqual(ext.grad.tolist(), [5.0, 5.0])

    def test_gradcheck_auxiliary_constant_and_complex_outputs(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor([-1.0, 2.0], dtype=torch.float64, device=dev, requires_grad=True)
                self.assertTrue(torch.autograd.gradcheck(lambda t: (t.square(), t > 0), (x,)))
                # Mixed differentiable + detached outputs compare only differentiable outputs (matching PyTorch).
                self.assertTrue(torch.autograd.gradcheck(lambda t: (t.square(), t.detach()), (x,)))
                # All-constant non-differentiable output checks numeric Jacobian == 0.
                self.assertTrue(torch.autograd.gradcheck(lambda t: torch.ones_like(t), (x,)))
                # Non-constant detached output must fail gradcheck.
                self.assertFalse(
                    torch.autograd.gradcheck(lambda t: (t * 2.0).detach(), (x,), raise_exception=False)
                )
                # Complex outputs check both real and imaginary parts.
                self.assertTrue(
                    torch.autograd.gradcheck(lambda t: torch.complex(t.square(), t * 3.0), (x,))
                )

                class WrongImagGrad(torch.autograd.Function):
                    @staticmethod
                    def forward(ctx, t):
                        return torch.complex(t * 2.0, t * 3.0)

                    @staticmethod
                    def backward(ctx, grad_out):
                        # Correct real derivative (2.0), wrong imag derivative (0.0 instead of 3.0).
                        return grad_out.real * 2.0

                self.assertFalse(
                    torch.autograd.gradcheck(WrongImagGrad.apply, (x,), raise_exception=False)
                )

    def test_linalg_pinv_uses_dtype_relative_cutoff(self):
        for dev in _NUMPY_CODE_DEVICES:
            with self.subTest(device=dev):
                a = torch.tensor([[1.0, 0.0], [0.0, 1e-8]], dtype=torch.float32, device=dev)
                self.assertEqual(torch.linalg.pinv(a)[1, 1].item(), 0.0)
                ac = a.to(torch.complex64)
                self.assertEqual(abs(torch.linalg.pinv(ac)[1, 1].item()), 0.0)

                # Native jittor.linalg.pinv and complex_pinv entry points directly.
                with jt.flag_scope(use_cuda=1 if dev == "cuda" else 0):
                    a_jt = jt.array([[1.0, 0.0], [0.0, 1e-8]], dtype="float32")
                    self.assertEqual(float(jt.linalg.pinv(a_jt)[1, 1].item()), 0.0)
                    cn = ComplexNumber(a_jt, jt.zeros_like(a_jt))
                    cn_pinv = complex_pinv(cn)
                    self.assertEqual(float(cn_pinv.real[1, 1].item()), 0.0)
                    self.assertEqual(float(cn_pinv.imag[1, 1].item()), 0.0)

    def test_linalg_eig_backward_eigenvalues_eigenvectors_close_gap_and_contracts(self):
        eig_devices = ("cpu", "cuda") if _cuda_eig_supported() else ("cpu",)
        for dev in eig_devices:
            with self.subTest(device=dev):
                a = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64, device=dev, requires_grad=True)
                evals, _ = torch.linalg.eig(a)
                evals.real.sum().backward()
                self.assertTrue(torch.allclose(a.grad, torch.eye(2, dtype=torch.float64, device=dev), atol=1e-5))

                # Individual eigenvalue derivative: d(lambda_0)/dA = [[1, 0], [-1, 0]]
                a2 = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64, device=dev, requires_grad=True)
                w2, _ = torch.linalg.eig(a2)
                idx0 = 0 if abs(w2[0].real.item() - 2.0) < abs(w2[1].real.item() - 2.0) else 1
                w2[idx0].real.backward()
                expected_w = torch.tensor([[1.0, 0.0], [-1.0, 0.0]], dtype=torch.float64, device=dev)
                self.assertTrue(torch.allclose(a2.grad, expected_w, atol=1e-5))

                # True eigenvector derivative: for A=[[2, 1], [0, 3]], v1 = [1, 1]/sqrt(2),
                # d(|v_{0,1}|^2)/dA = [[0.5, 0.5], [-0.5, -0.5]], verified analytically & via finite diff.
                a3 = torch.tensor([[2.0, 1.0], [0.0, 3.0]], dtype=torch.float64, device=dev, requires_grad=True)
                w3, v3 = torch.linalg.eig(a3)
                idx1 = 0 if abs(w3[0].real.item() - 3.0) < abs(w3[1].real.item() - 3.0) else 1
                (v3[0, idx1].abs() ** 2).backward()
                expected_v = torch.tensor([[0.5, 0.5], [-0.5, -0.5]], dtype=torch.float64, device=dev)
                self.assertTrue(torch.allclose(a3.grad, expected_v, atol=1e-5))

                # Finite-difference check on a general non-symmetric matrix with complex/real eigenvectors.
                def _eigvec_loss(mat):
                    _, vecs = torch.linalg.eig(mat)
                    return (vecs[0, 0].abs() ** 2) + 2.0 * (vecs[1, 1].abs() ** 2)

                a_fd = torch.tensor([[2.5, 0.8], [-0.3, 4.1]], dtype=torch.float64, device=dev, requires_grad=True)
                self.assertTrue(torch.autograd.gradcheck(_eigvec_loss, (a_fd,), eps=1e-6, atol=1e-4, rtol=1e-3))

                # Close-but-distinct float64 eigenvalues (gap = 5e-13) must NOT zero off-diagonal terms.
                gap = 5e-13
                off = 1e-13
                a_close = torch.tensor([[1.0, off], [0.0, 1.0 + gap]], dtype=torch.float64, device=dev, requires_grad=True)
                wc, vc = torch.linalg.eig(a_close)
                idx_hi = 0 if wc[0].real.item() > wc[1].real.item() else 1
                (vc[0, idx_hi].abs() ** 2).backward()
                # Exact d(|v_{0,hi}|^2)/dA_{01} = 2 * off * gap^2 / (off^2 + gap^2)^2
                exact_d01 = 2.0 * off * (gap ** 2) / ((off ** 2 + gap ** 2) ** 2)
                self.assertAlmostEqual(a_close.grad[0, 1].item() / exact_d01, 1.0, places=2)

                # Degenerate (repeated) eigenvalues with eigenvector grad raise RuntimeError.
                a_deg = torch.eye(2, dtype=torch.float64, device=dev, requires_grad=True)
                _, v_deg = torch.linalg.eig(a_deg)
                with self.assertRaises(RuntimeError):
                    (v_deg[0, 0].abs() ** 2).backward()

                # Complex phase-dependent loss raises RuntimeError; phase-invariant loss succeeds.
                a_rot = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64, device=dev, requires_grad=True)
                _, v_rot = torch.linalg.eig(a_rot)
                with self.assertRaises(RuntimeError):
                    v_rot.imag.sum().backward()

                a_rot2 = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64, device=dev, requires_grad=True)
                _, v_rot2 = torch.linalg.eig(a_rot2)
                (v_rot2[0, 0].abs() ** 2).backward()
                self.assertTrue(torch.all(torch.isfinite(a_rot2.grad)).item())

                # Batched phase check must be elementwise against absolute tolerance so neither
                # another batch item nor a large term in the SAME column can hide a phase error.
                rot = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64, device=dev)
                a_batch = torch.stack([rot, rot]).clone().detach().requires_grad_(True)
                _, v_batch = torch.linalg.eig(a_batch)
                loss_mixed = 2e8 * (v_batch[0, 0, 0].abs() ** 2) + v_batch[1].imag.sum()
                with self.assertRaises(RuntimeError):
                    loss_mixed.backward()

                a_diag = torch.diag(torch.tensor([1.0, 2.0], dtype=torch.complex128, device=dev)).clone().detach().requires_grad_(True)
                _, v_diag = torch.linalg.eig(a_diag)
                loss_same_col = 2e8 * (v_diag[1, 0] * v_diag[0, 0].conj()).real + v_diag[0, 0].imag
                with self.assertRaises(RuntimeError):
                    loss_same_col.backward()


class TestDistributionsAndSamplerRegressions(unittest.TestCase):
    def test_student_t_reproducible_seed_df_dependence_and_fp16_cuda(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                # Same seed + same df must produce identical draws (CPU & CUDA).
                torch.manual_seed(17)
                a1 = StudentT(torch.tensor(1.0, device=dev)).sample((16,)).tolist()
                torch.manual_seed(17)
                a2 = StudentT(torch.tensor(1.0, device=dev)).sample((16,)).tolist()
                self.assertEqual(a1, a2)

                # Same seed + different df must differ.
                torch.manual_seed(17)
                b = StudentT(torch.tensor(30.0, device=dev)).sample((16,)).tolist()
                self.assertNotEqual(a1, b)

                df = torch.tensor(3.0, device=dev, requires_grad=True)
                s = StudentT(df).rsample((8,))
                g, = torch.autograd.grad(s.pow(2).mean(), df)
                self.assertTrue(math.isfinite(g.item()))
                self.assertNotEqual(g.item(), 0.0)

        if jt.has_cuda:
            for narrow_dt in (torch.float16, torch.bfloat16):
                with self.subTest(device="cuda", dtype=narrow_dt):
                    df_n = torch.tensor(4.0, dtype=narrow_dt, device="cuda", requires_grad=True)
                    samp = StudentT(df_n).rsample((8,))
                    self.assertEqual(samp.dtype, narrow_dt)
                    self.assertEqual(samp.device.type, "cuda")
                    gn, = torch.autograd.grad(samp.float().pow(2).mean(), df_n)
                    self.assertTrue(math.isfinite(float(gn.float().item())))

        # Mixed-dtype StudentT follows PyTorch's df-driven sampling + loc/scale tensor promotion:
        # 0-D float64 loc/scale with 1-D float32 sample stays float32; 1-D float64 promotes to float64.
        for dev in _DEVICES:
            with self.subTest(device=dev, case="mixed_dtype_promotion"):
                s_scalar64 = StudentT(
                    torch.tensor(4.0, dtype=torch.float32, device=dev),
                    loc=torch.tensor(1.0, dtype=torch.float64, device=dev),
                    scale=torch.tensor(2.0, dtype=torch.float64, device=dev),
                ).rsample((8,))
                self.assertEqual(s_scalar64.dtype, torch.float32)
                self.assertEqual(s_scalar64.device.type, dev)

                s_vec64 = StudentT(
                    torch.tensor(4.0, dtype=torch.float32, device=dev),
                    loc=torch.tensor([1.0], dtype=torch.float64, device=dev),
                    scale=torch.tensor([2.0], dtype=torch.float64, device=dev),
                ).rsample((8,))
                self.assertEqual(s_vec64.dtype, torch.float64)
                self.assertEqual(s_vec64.device.type, dev)

                s_batch_df = StudentT(
                    torch.tensor([4.0, 5.0], dtype=torch.float32, device=dev),
                    loc=torch.tensor(1.0, dtype=torch.float64, device=dev),
                    scale=torch.tensor(2.0, dtype=torch.float64, device=dev),
                ).rsample((8,))
                self.assertEqual(s_batch_df.dtype, torch.float64)
                self.assertEqual(tuple(s_batch_df.shape), (8, 2))

                s16_i64 = StudentT(
                    torch.tensor(4.0, dtype=torch.float16, device=dev),
                    loc=torch.tensor(1, dtype=torch.int64, device=dev),
                ).rsample((8,))
                self.assertEqual(s16_i64.dtype, torch.float16)
                self.assertEqual(s16_i64.device.type, dev)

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

    def test_multivariate_normal_batched_broadcasting_and_matrix_param_forms(self):
        # Float32 exercises the no-CuPy CUDA eager fast path; float64 tests fallback when available.
        dtype_device_pairs = [(torch.float32, dev) for dev in _DEVICES] + [
            (torch.float64, dev) for dev in _NUMPY_CODE_DEVICES
        ]
        for dtype, dev in dtype_device_pairs:
            with self.subTest(device=dev, dtype=dtype):
                loc = torch.zeros(2, 2, dtype=dtype, device=dev)
                cov = torch.stack([
                    torch.eye(2, dtype=dtype, device=dev),
                    2.0 * torch.eye(2, dtype=dtype, device=dev),
                ])
                dist = MultivariateNormal(loc, covariance_matrix=cov)
                self.assertEqual(tuple(dist.batch_shape), (2,))
                self.assertEqual(tuple(dist.event_shape), (2,))
                lp = dist.log_prob(loc)
                self.assertEqual(tuple(lp.shape), (2,))
                self.assertAlmostEqual(lp[0].item(), -math.log(2.0 * math.pi), places=4)
                self.assertAlmostEqual(lp[1].item(), -math.log(2.0 * math.pi) - math.log(2.0), places=4)
                samp = dist.rsample((256,))
                self.assertEqual(tuple(samp.shape), (256, 2, 2))
                self.assertTrue(torch.all(torch.isfinite(samp)).item())
                self.assertLess(float(samp.mean(0).abs().max().item()), 0.35)
                self.assertEqual(dist.variance.tolist(), [[1.0, 1.0], [2.0, 2.0]])

                # Matrix-only batch -> mean broadcasts to batch_shape + event_shape.
                loc_unbatched = torch.tensor([1.0, -1.0], dtype=dtype, device=dev)
                for kw in (
                    {"covariance_matrix": cov},
                    {"precision_matrix": torch.stack([torch.eye(2, dtype=dtype, device=dev),
                                                      0.5 * torch.eye(2, dtype=dtype, device=dev)])},
                    {"scale_tril": torch.stack([torch.eye(2, dtype=dtype, device=dev),
                                                math.sqrt(2.0) * torch.eye(2, dtype=dtype, device=dev)])},
                ):
                    d_mat = MultivariateNormal(loc_unbatched, **kw)
                    self.assertEqual(tuple(d_mat.batch_shape), (2,))
                    self.assertEqual(tuple(d_mat.mean.shape), (2, 2))
                    self.assertEqual(d_mat.mean.tolist(), [[1.0, -1.0], [1.0, -1.0]])
                    self.assertEqual(tuple(d_mat.entropy().shape), (2,))

                # Loc-only batch -> entropy broadcasts to batch_shape.
                d_loc = MultivariateNormal(
                    torch.zeros(3, 2, dtype=dtype, device=dev),
                    covariance_matrix=torch.eye(2, dtype=dtype, device=dev),
                )
                self.assertEqual(tuple(d_loc.batch_shape), (3,))
                ent = d_loc.entropy()
                self.assertEqual(tuple(ent.shape), (3,))
                expected_ent = 1.0 + math.log(2.0 * math.pi)
                for v in ent.tolist():
                    self.assertAlmostEqual(v, expected_ent, places=4)

    def test_transformed_distribution_and_compose_transform_event_broadcasting(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                # Vector scale with event_dim=1.
                base = Normal(torch.zeros(2, device=dev), torch.ones(2, device=dev))
                transform = AffineTransform(0.0, torch.tensor([2.0, 3.0], device=dev), event_dim=1)
                dist = TransformedDistribution(base, transform)
                self.assertEqual(tuple(dist.batch_shape), ())
                self.assertEqual(tuple(dist.event_shape), (2,))
                lp = dist.log_prob(torch.zeros(2, device=dev))
                self.assertEqual(lp.ndim, 0)
                expected = -math.log(2.0 * math.pi) - math.log(6.0)
                self.assertAlmostEqual(lp.item(), expected, places=4)

                # 2-D event (2, 3) with scalar scale=2.0 -> each of 6 elements contributes log(2).
                base2d = Normal(torch.zeros(2, 3, device=dev), torch.ones(2, 3, device=dev))
                t2d = AffineTransform(0.0, 2.0, event_dim=2)
                dist2d = TransformedDistribution(base2d, t2d)
                self.assertEqual(tuple(dist2d.batch_shape), ())
                self.assertEqual(tuple(dist2d.event_shape), (2, 3))
                lp2d = dist2d.log_prob(torch.zeros(2, 3, device=dev))
                self.assertEqual(lp2d.ndim, 0)
                expected2d = -3.0 * math.log(2.0 * math.pi) - 6.0 * math.log(2.0)
                self.assertAlmostEqual(lp2d.item(), expected2d, places=4)

                # ComposeTransform propagates internal event_dim and broadcasts scalar scales.
                comp = ComposeTransform([
                    AffineTransform(0.0, 2.0, event_dim=0),
                    AffineTransform(0.0, 3.0, event_dim=2),
                ])
                self.assertEqual(comp.event_dim, 2)
                dist_comp = TransformedDistribution(base2d, comp)
                self.assertEqual(tuple(dist_comp.batch_shape), ())
                self.assertEqual(tuple(dist_comp.event_shape), (2, 3))
                lp_comp = dist_comp.log_prob(torch.zeros(2, 3, device=dev))
                self.assertEqual(lp_comp.ndim, 0)
                expected_comp = -3.0 * math.log(2.0 * math.pi) - 6.0 * math.log(6.0)
                self.assertAlmostEqual(lp_comp.item(), expected_comp, places=4)

                # Event-dim-changing transform: CorrCholeskyTransform maps (3,) -> (3, 3)
                # and its Jacobian must NOT be summed 3x or misreport event_shape.
                base_corr = Independent(Normal(torch.zeros(3, device=dev), torch.ones(3, device=dev)), 1)
                corr_t = CorrCholeskyTransform()
                td_corr = TransformedDistribution(base_corr, corr_t)
                self.assertEqual(tuple(td_corr.batch_shape), ())
                self.assertEqual(tuple(td_corr.event_shape), (3, 3))
                y_corr = td_corr.rsample()
                self.assertEqual(tuple(y_corr.shape), (3, 3))
                x_corr = corr_t.inv(y_corr)
                expected_corr_lp = base_corr.log_prob(x_corr) - corr_t.log_abs_det_jacobian(x_corr, y_corr)
                self.assertAlmostEqual(td_corr.log_prob(y_corr).item(), expected_corr_lp.item(), places=4)

                # Transform broadcasting expands scalar base_dist (including StudentT) so batch lanes draw independently.
                td_exp = TransformedDistribution(
                    Normal(torch.tensor(0.0, device=dev), torch.tensor(1.0, device=dev)),
                    AffineTransform(torch.zeros(2, device=dev), torch.ones(2, device=dev), event_dim=0),
                )
                self.assertEqual(tuple(td_exp.batch_shape), (2,))
                self.assertEqual(tuple(td_exp.event_shape), ())
                exp_draws = td_exp.sample((32,))
                self.assertEqual(tuple(exp_draws.shape), (32, 2))
                self.assertFalse(torch.allclose(exp_draws[:, 0], exp_draws[:, 1]))

                td_st = TransformedDistribution(
                    StudentT(torch.tensor(4.0, device=dev)),
                    AffineTransform(torch.zeros(2, device=dev), torch.ones(2, device=dev), event_dim=0),
                )
                self.assertEqual(tuple(td_st.batch_shape), (2,))
                self.assertEqual(tuple(td_st.rsample((3,)).shape), (3, 2))
                with self.assertRaises(ValueError):
                    StudentT(torch.tensor([4.0, 5.0], device=dev)).expand((1,))
                with self.assertRaises(ValueError):
                    TransformedDistribution(
                        Normal(torch.tensor(0.0, device=dev), torch.tensor(1.0, device=dev)),
                        CorrCholeskyTransform(),
                    )

    def test_poisson_log_prob_zero_at_zero_rate(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                dist = Poisson(torch.tensor([0.0, 2.0], device=dev))
                got = dist.log_prob(torch.zeros(2, device=dev)).tolist()
                self.assertAlmostEqual(got[0], 0.0, places=5)
                self.assertAlmostEqual(got[1], -2.0, places=5)

    def test_weighted_random_sampler_shared_validation_and_torch_rng(self):
        # Default generator=None uses Torch RNG stream (reproducible under torch.manual_seed).
        torch.manual_seed(11)
        def1 = list(WeightedRandomSampler([1.0, 2.0, 3.0], 8))
        torch.manual_seed(11)
        def2 = list(WeightedRandomSampler([1.0, 2.0, 3.0], 8))
        self.assertEqual(def1, def2)

        # Explicit generator advances state and reproduces draws.
        gen1 = torch.Generator().manual_seed(7)
        before = gen1.get_state().tolist()
        draws1 = list(WeightedRandomSampler([1.0, 2.0, 3.0], 8, generator=gen1))
        after = gen1.get_state().tolist()
        self.assertNotEqual(after, before)

        gen2 = torch.Generator().manual_seed(7)
        draws2 = list(WeightedRandomSampler([1.0, 2.0, 3.0], 8, generator=gen2))
        self.assertEqual(draws1, draws2)

        # Shared validation rejects negative/all-zero weights and invalid counts for both modes.
        with self.assertRaises(RuntimeError):
            WeightedRandomSampler([-1.0, 2.0], 4)
        with self.assertRaises(RuntimeError):
            WeightedRandomSampler([0.0, 0.0], 4)
        with self.assertRaises(ValueError):
            WeightedRandomSampler([1.0, 2.0], 0)
        with self.assertRaises(RuntimeError):
            WeightedRandomSampler([1.0, 0.0], 2, replacement=False)

        # Tiny float64 weights below 1e-38 must retain their relative ordering (not clamp to equal).
        torch.manual_seed(123)
        tiny_w = torch.tensor([1e-40, 1e-300], dtype=torch.float64)
        picks = [int(torch.multinomial(tiny_w, 1, replacement=False).item()) for _ in range(16)]
        self.assertEqual(picks, [0] * 16)


if __name__ == "__main__":
    unittest.main()
