"""Regression tests for Sequential buffer load_state_dict, torch.func grad/jacrev/functional_call,
optimizer.add_param_group default lr, ReduceLROnPlateau rel threshold & cooldown,
batched Uniform KL divergence, index_put_ negative indices, Torch Dropout training default,
rectangular full SVD backward, N-D nll_loss with ignore_index>=C, empty EmbeddingBag rows,
take_along_dim input broadcasting, float64 CPU FFT precision, and complex slogdet logabsdet dtype.
"""

import math
import unittest

import numpy as np

import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Uniform, kl_divergence


def _devices():
    return ("cpu", "cuda") if jt.has_cuda else ("cpu",)


class TestFuncSchedulerIndexingLinalgFftRegressions(unittest.TestCase):
    def test_sequential_load_state_dict_updates_own_registered_buffer(self):
        m = nn.Sequential(nn.Identity())
        m.register_buffer("scale", torch.tensor(1.0, dtype=torch.float32))
        res = m.load_state_dict({"scale": torch.tensor(2.5, dtype=torch.float32)}, strict=True)
        self.assertEqual(res.missing_keys, [])
        self.assertEqual(res.unexpected_keys, [])
        self.assertAlmostEqual(float(m.scale.item()), 2.5, places=6)

    def test_torch_func_grad_grad_and_value_and_jacrev_on_plain_tensors(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                x = torch.tensor([3.0, -4.0], dtype=torch.float32, device=dev)
                self.assertFalse(x.requires_grad)

                g = torch.func.grad(lambda t: (t * t).sum())(x)
                np.testing.assert_allclose(g.detach().cpu().numpy(), [6.0, -8.0], atol=1e-5)
                self.assertFalse(x.requires_grad)

                g2, val = torch.func.grad_and_value(lambda t: (t * t).sum())(x)
                np.testing.assert_allclose(g2.detach().cpu().numpy(), [6.0, -8.0], atol=1e-5)
                self.assertAlmostEqual(float(val.item()), 25.0, places=5)

                jac = torch.func.jacrev(lambda t: t * t)(x)
                np.testing.assert_allclose(jac.detach().cpu().numpy(), [[6.0, 0.0], [0.0, -8.0]], atol=1e-5)

    def test_functional_call_preserves_tied_weights(self):
        class _Tied(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = self.decoder = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))

            def forward(self, x):
                return self.decoder * (self.encoder * x)

        mod = _Tied()
        out_tied = torch.func.functional_call(
            mod, {"encoder": torch.tensor(2.0, dtype=torch.float32)}, (torch.tensor(1.0, dtype=torch.float32),)
        )
        self.assertAlmostEqual(float(out_tied.item()), 4.0, places=6)
        self.assertAlmostEqual(float(mod.encoder.item()), 1.0, places=6)
        self.assertAlmostEqual(float(mod.decoder.item()), 1.0, places=6)

        out_untied = torch.func.functional_call(
            mod,
            {"encoder": torch.tensor(2.0, dtype=torch.float32)},
            (torch.tensor(1.0, dtype=torch.float32),),
            tie_weights=False,
        )
        self.assertAlmostEqual(float(out_untied.item()), 2.0, places=6)

        with self.assertRaises(ValueError):
            torch.func.functional_call(
                mod,
                {
                    "encoder": torch.tensor(2.0, dtype=torch.float32),
                    "decoder": torch.tensor(3.0, dtype=torch.float32),
                },
                (torch.tensor(1.0, dtype=torch.float32),),
                tie_weights=True,
            )

    def test_optimizer_add_param_group_inherits_default_lr_for_scheduler(self):
        for opt_cls in (torch.optim.SGD, torch.optim.Adam, torch.optim.AdamW, torch.optim.RMSprop):
            head = nn.Parameter(torch.ones(1, dtype=torch.float32))
            backbone = nn.Parameter(torch.ones(1, dtype=torch.float32))
            opt = opt_cls([head], lr=0.125)
            opt.add_param_group({"params": [backbone]})
            self.assertEqual(opt.param_groups[1]["lr"], 0.125)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
            sched.step()
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.0625, places=7)
            self.assertAlmostEqual(opt.param_groups[1]["lr"], 0.0625, places=7)

    def test_reduce_lr_on_plateau_rel_threshold_and_cooldown(self):
        opt = torch.optim.SGD([nn.Parameter(torch.ones(1, dtype=torch.float32))], lr=0.125)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, factor=0.5, patience=0, cooldown=2
        )
        lrs = []
        for loss in (100.0, 99.995, 99.995, 99.995, 99.995):
            sched.step(loss)
            lrs.append(sched.get_last_lr()[0])
        # 99.995 is NOT < 100*(1-1e-4)=99.99 -> reduces on step 2, then 2 cooldown steps, then reduces again on step 5.
        np.testing.assert_allclose(lrs, [0.125, 0.0625, 0.0625, 0.0625, 0.03125], rtol=1e-6)

        # Resume preserves cooldown_counter
        opt2 = torch.optim.SGD([nn.Parameter(torch.ones(1, dtype=torch.float32))], lr=0.125)
        sched2 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt2, factor=0.5, patience=0, cooldown=2)
        sched2.step(100.0)
        sched2.step(99.995)  # triggers reduction, sets cooldown_counter=2
        saved_opt, saved_sched = opt2.state_dict(), sched2.state_dict()
        opt3 = torch.optim.SGD([nn.Parameter(torch.ones(1, dtype=torch.float32))], lr=0.125)
        sched3 = torch.optim.lr_scheduler.ReduceLROnPlateau(opt3, factor=0.5, patience=0, cooldown=2)
        opt3.load_state_dict(saved_opt)
        sched3.load_state_dict(saved_sched)
        sched3.step(99.995)
        self.assertAlmostEqual(sched3.get_last_lr()[0], 0.0625, places=7)

    def test_batched_uniform_kl_divergence(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                low = torch.tensor([0.0, 0.0], dtype=torch.float32, device=dev)
                p = Uniform(low, torch.tensor([1.0, 2.0], dtype=torch.float32, device=dev))
                q = Uniform(low, torch.tensor([2.0, 1.0], dtype=torch.float32, device=dev))
                out = kl_divergence(p, q).cpu().numpy()
                np.testing.assert_allclose(out[0], math.log(2.0), atol=1e-5)
                self.assertTrue(np.isposinf(out[1]))

    def test_index_put_accumulate_wraps_negative_indices(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                x = torch.zeros((2, 3), dtype=torch.float32, device=dev)
                x.index_put_(
                    (torch.tensor([1], device=dev), torch.tensor([-1], device=dev)),
                    torch.tensor([4.0], dtype=torch.float32, device=dev),
                    accumulate=True,
                )
                np.testing.assert_allclose(
                    x.cpu().numpy(), [[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], atol=1e-6
                )

                y = torch.zeros((2, 3), dtype=torch.float32, device=dev)
                out = y.index_put(
                    (torch.tensor([-1, -1], device=dev), torch.tensor([-1, -1], device=dev)),
                    torch.tensor([1.5, 2.5], dtype=torch.float32, device=dev),
                    accumulate=True,
                )
                np.testing.assert_allclose(
                    out.cpu().numpy(), [[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]], atol=1e-6
                )

    def test_fresh_torch_dropout_starts_in_training_mode(self):
        d = nn.Dropout(0.5)
        self.assertTrue(d.training)
        x = torch.ones(256, dtype=torch.float32)
        y = d(x).cpu().numpy()
        self.assertTrue(np.all((y == 0.0) | (y == 2.0)))
        self.assertGreater(int(np.sum(y == 0.0)), 0)
        self.assertGreater(int(np.sum(y == 2.0)), 0)

        d2 = nn.Dropout2d(0.5)
        self.assertTrue(d2.training)

    def test_rectangular_full_svd_backward(self):
        # Full non-square SVD uses host numpy_code (no cuSOLVER full SVD path).
        with jt.flag_scope(use_cuda=0):
            a = torch.tensor(
                [[3.0, 0.0], [0.0, 2.0], [0.0, 0.0]],
                dtype=torch.float32,
                device="cpu",
                requires_grad=True,
            )
            res = torch.linalg.svd(a)
            self.assertEqual(tuple(res.U.shape), (3, 3))
            self.assertEqual(tuple(res.S.shape), (2,))
            self.assertEqual(tuple(res.Vh.shape), (2, 2))
            res.S.sum().backward()
            self.assertIsNotNone(a.grad)
            np.testing.assert_allclose(
                a.grad.cpu().numpy(),
                [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
                atol=1e-5,
            )

    def test_nll_loss_nd_segmentation_and_ignore_index_255(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                logp = torch.zeros((1, 2, 1, 2), dtype=torch.float32, device=dev).log_softmax(dim=1)
                logp.requires_grad_(True)
                labels = torch.tensor([[[0, 255]]], dtype=torch.int64, device=dev)
                out_none = F.nll_loss(logp, labels, ignore_index=255, reduction="none")
                self.assertEqual(tuple(out_none.shape), (1, 1, 2))
                np.testing.assert_allclose(
                    out_none.detach().cpu().numpy(), [[[math.log(2.0), 0.0]]], atol=1e-5
                )

                out_mean = F.nll_loss(logp, labels, ignore_index=255, reduction="mean")
                self.assertAlmostEqual(float(out_mean.item()), math.log(2.0), places=5)
                out_mean.backward()
                self.assertIsNotNone(logp.grad)
                np.testing.assert_allclose(
                    logp.grad.cpu().numpy(), [[[[ -1.0, 0.0]], [[0.0, 0.0]]]], atol=1e-5
                )

    def test_embedding_bag_empty_rows_return_zero_not_nan(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                for mode in ("mean", "sum", "max"):
                    w = torch.tensor([[2.0, 0.0], [4.0, 6.0]], dtype=torch.float32, device=dev, requires_grad=True)
                    idx = torch.tensor([0, 1], dtype=torch.int64, device=dev)
                    offsets = torch.tensor([0, 0], dtype=torch.int64, device=dev)
                    out = F.embedding_bag(idx, w, offsets, mode=mode)
                    out_np = out.detach().cpu().numpy()
                    self.assertTrue(np.all(np.isfinite(out_np)))
                    np.testing.assert_allclose(out_np[0], [0.0, 0.0], atol=1e-6)
                    if mode == "mean":
                        np.testing.assert_allclose(out_np[1], [3.0, 3.0], atol=1e-6)
                    out.sum().backward()
                    self.assertIsNotNone(w.grad)

    def test_take_along_dim_broadcasts_shared_input(self):
        for dev in _devices():
            with jt.flag_scope(use_cuda=int(dev == "cuda")):
                x = torch.tensor([[3.0, 7.0, 9.0]], dtype=torch.float32, device=dev)
                idx = torch.tensor([[0], [2]], dtype=torch.int64, device=dev)
                out = torch.take_along_dim(x, idx, dim=1)
                np.testing.assert_allclose(out.cpu().numpy(), [[3.0], [9.0]], atol=1e-6)

    def test_cpu_rfft_float64_preserves_double_precision(self):
        with jt.flag_scope(use_cuda=0):
            try:
                x = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
                out = torch.fft.rfft(x)
                expected = math.sqrt(0.5)
                self.assertAlmostEqual(float(out.real[1].item()), expected, places=12)
            finally:
                jt.fft._dft_mat_cache.clear()

    def test_complex_slogdet_returns_real_logabsdet(self):
        # Complex slogdet uses host numpy_code (no cuSOLVER complex slogdet path).
        with jt.flag_scope(use_cuda=0):
            for c_dtype, r_dtype in ((torch.complex64, torch.float32), (torch.complex128, torch.float64)):
                a = torch.tensor([[2.0j]], dtype=c_dtype, device="cpu", requires_grad=True)
                sign, logabsdet = torch.linalg.slogdet(a)
                self.assertTrue(sign.is_complex())
                self.assertFalse(logabsdet.is_complex())
                self.assertEqual(logabsdet.dtype, r_dtype)
                np.testing.assert_allclose(logabsdet.detach().cpu().numpy(), math.log(2.0), atol=1e-5)
                logabsdet.sum().backward()
                self.assertIsNotNone(a.grad)


if __name__ == "__main__":
    unittest.main()
