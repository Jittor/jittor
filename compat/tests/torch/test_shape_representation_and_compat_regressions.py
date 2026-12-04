"""Regression tests for Torch shape/0-D/empty-axis alignment and NN/optim/spectral fixes."""

import math
from operator import length_hint
import unittest

import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Gumbel
from torch.nn.utils import remove_weight_norm, weight_norm
from torch.optim.lr_scheduler import LinearLR, MultiplicativeLR, SequentialLR

_DEVICES = ("cpu", "cuda") if jt.has_cuda else ("cpu",)


class TestShapeRepresentationAndEmptyAxisRegressions(unittest.TestCase):
    def test_torch_size_slicing_and_concatenation_preserve_type(self):
        x = torch.ones(2, 3)
        s = x.size()
        self.assertIsInstance(s, torch.Size)
        self.assertIsInstance(s[:1], torch.Size)
        self.assertEqual(s[:1].numel(), 2)
        self.assertIsInstance(s + (4,), torch.Size)
        self.assertEqual((s + (4,)).numel(), 24)
        self.assertIsInstance((4,) + s, torch.Size)
        self.assertIsInstance(s * 2, torch.Size)

    def test_scalar_len_and_size_raise_standard_exceptions(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor(3, device=dev)
                with self.assertRaises(TypeError):
                    len(x)
                self.assertEqual(length_hint(x, 0), 0)
                with self.assertRaises(IndexError):
                    x.size(0)

    def test_cat_all_zero_numel_preserves_summed_dim(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.empty(2, 0, 1, device=dev, dtype=torch.float32)
                y = torch.empty(3, 0, 1, device=dev, dtype=torch.float64)
                out = torch.cat([x, y], dim=0)
                self.assertEqual(tuple(out.shape), (5, 0, 1))
                self.assertEqual(out.dtype, torch.float64)
                self.assertEqual(torch.device(str(out.device)).type, dev)
                with self.assertRaises(IndexError):
                    torch.cat([x, y], dim=3)

    def test_split_and_chunk_on_zero_length_axis_preserve_views(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.empty(0, 1, device=dev)
                s2 = x.split(2)
                s0 = x.split(0)
                c3 = x.chunk(3)
                self.assertEqual([tuple(t.shape) for t in s2], [(0, 1)])
                self.assertEqual([tuple(t.shape) for t in s0], [(0, 1)])
                self.assertEqual([tuple(t.shape) for t in c3], [(0, 1)] * 3)
                self.assertTrue(s2[0]._is_view())
                self.assertTrue(s0[0]._is_view())
                self.assertTrue(all(t._is_view() for t in c3))

    def test_unflatten_infers_and_validates_dim_with_empty_batch(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.empty(0, 6, 1, device=dev)
                self.assertEqual(tuple(x.unflatten(1, (2, -1)).shape), (0, 2, 3, 1))
                with self.assertRaises(RuntimeError):
                    x.unflatten(1, (2, 4))
                with self.assertRaises(RuntimeError):
                    x.unflatten(1, (4, -1))
                with self.assertRaises(IndexError):
                    x.unflatten(5, (2, 3))

    def test_linspace_steps_zero_returns_empty_vector(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                out = torch.linspace(0.0, 1.0, steps=0, device=dev)
                self.assertEqual(tuple(out.shape), (0,))

    def test_scalar_bool_mask_in_tuple_index_reads_and_writes(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.ones(2, device=dev)
                t_out = x[:, torch.tensor(True, device=dev)]
                f_out = x[..., torch.tensor(False, device=dev)]
                self.assertEqual(tuple(t_out.shape), (2, 1))
                self.assertEqual(tuple(f_out.shape), (2, 0))

                # Torch write paths: True, False, single-tuple, and Ellipsis
                w1 = torch.zeros(2, device=dev)
                w1[:, torch.tensor(True, device=dev)] = torch.tensor([[3.0], [4.0]], device=dev)
                self.assertEqual(w1.tolist(), [3.0, 4.0])

                w1[:, torch.tensor(False, device=dev)] = 9.0
                self.assertEqual(w1.tolist(), [3.0, 4.0])

                w2 = torch.zeros(2, 3, device=dev)
                w2[(torch.tensor(True, device=dev),)] = 5.0
                self.assertEqual(w2.tolist(), [[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]])

                w2[(torch.tensor(False, device=dev),)] = 8.0
                self.assertEqual(w2.tolist(), [[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]])

                w3 = torch.zeros(2, 3, device=dev)
                w3[..., torch.tensor(True, device=dev)] = 7.0
                self.assertEqual(w3.tolist(), [[7.0, 7.0, 7.0], [7.0, 7.0, 7.0]])

                w3[..., torch.tensor(False, device=dev)] = 9.0
                self.assertEqual(w3.tolist(), [[7.0, 7.0, 7.0], [7.0, 7.0, 7.0]])

                # Native jittor.Var read and write paths
                with jt.flag_scope(use_cuda=1 if dev == "cuda" else 0):
                    nx = jt.zeros((2, 3), dtype="float32")
                    m_true = jt.array(True)
                    m_false = jt.array(False)
                    self.assertEqual(tuple(nx[:, m_true].shape), (2, 1, 3))
                    self.assertEqual(tuple(nx[..., m_false].shape), (2, 3, 0))
                    nx[(m_true,)] = 4.0
                    self.assertEqual(nx.tolist(), [[4.0, 4.0, 4.0], [4.0, 4.0, 4.0]])
                    nx[(m_false,)] = 9.0
                    self.assertEqual(nx.tolist(), [[4.0, 4.0, 4.0], [4.0, 4.0, 4.0]])
                    nx[..., m_true] = 6.0
                    self.assertEqual(nx.tolist(), [[6.0, 6.0, 6.0], [6.0, 6.0, 6.0]])

    def test_functional_squeeze_tuple_dims_scalar_and_duplicate_rejection(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.ones(1, 2, 1, device=dev)
                self.assertEqual(tuple(torch.squeeze(x, (0, 2)).shape), (2,))
                with self.assertRaises(RuntimeError):
                    torch.squeeze(x, (0, 0))
                with self.assertRaises(RuntimeError):
                    torch.squeeze(x, (0, -3))
                s = torch.tensor(2.0, device=dev)
                self.assertEqual(tuple(torch.squeeze(s, 0).shape), ())
                self.assertEqual(tuple(torch.squeeze(s, -1).shape), ())
                with self.assertRaises(RuntimeError):
                    torch.squeeze(s, (0, -1))

    def test_movedim_and_swapaxes_on_scalars(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor(2.0, device=dev)
                self.assertEqual(tuple(torch.movedim(x, 0, -1).shape), ())
                self.assertEqual(tuple(torch.swapaxes(x, 0, -1).shape), ())

    def test_broadcast_to_accepts_minus_one(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.ones(1, 1, device=dev)
                self.assertEqual(tuple(torch.broadcast_to(x, (0, -1)).shape), (0, 1))

    def test_meshgrid_accepts_scalar_coordinates(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                a, b = torch.meshgrid(
                    torch.tensor(0.0, device=dev),
                    torch.tensor([0.0, 1.0], device=dev),
                    indexing="ij",
                )
                self.assertEqual(tuple(a.shape), (1, 2))
                self.assertEqual(tuple(b.shape), (1, 2))


class TestReductionsAndDistributionShapeRegressions(unittest.TestCase):
    def test_scalar_explicit_dim_reductions_and_storage_semantics(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.tensor(3.5, device=dev)
                s_out = x.sum(dim=(0,), keepdim=True)
                p_out = x.prod(dim=0)
                m_out = x.mean(dim=0)
                am = torch.aminmax(x, dim=0)
                self.assertEqual(tuple(s_out.shape), ())
                self.assertEqual(tuple(m_out.shape), ())
                self.assertEqual(tuple(p_out.shape), ())
                self.assertEqual(tuple(x.argmax(dim=0).shape), ())
                self.assertEqual(tuple(x.argmin(dim=0).shape), ())
                self.assertEqual(tuple(x.max(dim=0).values.shape), ())
                self.assertEqual(tuple(x.min(dim=0).values.shape), ())
                self.assertEqual(tuple(am.min.shape), ())
                self.assertAlmostEqual(am.min.item(), 3.5, places=5)
                self.assertAlmostEqual(am.max.item(), 3.5, places=5)

                # Mutating reduction output must not alias input scalar.
                s_out.add_(1.0)
                p_out.add_(2.0)
                am.min.add_(3.0)
                self.assertAlmostEqual(x.item(), 3.5, places=5)

                # Integer scalar prod promotes to int64 by default; out= writes target.
                xi = torch.tensor(7, dtype=torch.int32, device=dev)
                pi = xi.prod(dim=0)
                self.assertEqual(pi.dtype, torch.int64)
                self.assertEqual(pi.item(), 7)
                out_buf = torch.empty((), dtype=torch.int32, device=dev)
                res_buf = xi.prod(dim=0, out=out_buf)
                self.assertIs(res_buf, out_buf)
                self.assertEqual(out_buf.item(), 7)

                # Duplicate and out-of-range scalar dims must fail.
                with self.assertRaises(RuntimeError):
                    x.sum(dim=(0, -1))
                with self.assertRaises(RuntimeError):
                    x.mean(dim=(0, 0))
                with self.assertRaises(RuntimeError):
                    x.prod(dim=(0, -1))
                with self.assertRaises(IndexError):
                    torch.aminmax(x, dim=1)

    def test_full_reductions_honor_keepdim_true(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x = torch.ones(2, 1, device=dev)
                for op in (torch.argmin, torch.argmax, torch.nansum, torch.nanmean):
                    self.assertEqual(tuple(op(x, dim=None, keepdim=True).shape), (1, 1))
                self.assertEqual(tuple(torch.aminmax(x, keepdim=True).min.shape), (1, 1))
                self.assertEqual(tuple(torch.norm(x, p=1, keepdim=True).shape), (1, 1))
                self.assertEqual(tuple(torch.linalg.vector_norm(x, keepdim=True).shape), (1, 1))

    def test_logsumexp_full_empty_scalar_int_and_backward(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                full = torch.logsumexp(torch.ones(2, 1, device=dev), (0, 1))
                self.assertEqual(tuple(full.shape), ())

                # Empty reduced axis preserves autograd graph and yields -inf.
                emp_in = torch.empty(0, 1, device=dev, requires_grad=True)
                emp = torch.logsumexp(emp_in, dim=0)
                self.assertEqual(tuple(emp.shape), (1,))
                self.assertEqual(emp[0].item(), float("-inf"))
                g_emp, = torch.autograd.grad(emp.sum(), emp_in)
                self.assertEqual(tuple(g_emp.shape), (0, 1))

                # Empty non-reduced axis also preserves autograd graph.
                emp2_in = torch.empty(0, 3, device=dev, requires_grad=True)
                emp2 = torch.logsumexp(emp2_in, dim=1)
                self.assertEqual(tuple(emp2.shape), (0,))
                g_emp2, = torch.autograd.grad(emp2.sum(), emp2_in)
                self.assertEqual(tuple(g_emp2.shape), (0, 3))

                # 0-D scalar input and backward.
                s_in = torch.tensor(2.5, device=dev, requires_grad=True)
                s_out = torch.logsumexp(s_in, dim=0)
                self.assertEqual(tuple(s_out.shape), ())
                self.assertAlmostEqual(s_out.item(), 2.5, places=5)
                gs, = torch.autograd.grad(s_out, s_in)
                self.assertAlmostEqual(gs.item(), 1.0, places=5)

                # Integer promotion (both empty and non-empty).
                int_emp = torch.logsumexp(torch.empty(0, 2, dtype=torch.int64, device=dev), dim=0)
                self.assertEqual(int_emp.dtype, torch.float32)
                self.assertEqual(int_emp[0].item(), float("-inf"))
                int_val = torch.logsumexp(torch.tensor([0, 0], dtype=torch.int32, device=dev), dim=0)
                self.assertEqual(int_val.dtype, torch.float32)
                self.assertAlmostEqual(int_val.item(), math.log(2.0), places=5)

                # Out-of-range and duplicate dims must fail.
                with self.assertRaises(IndexError):
                    torch.logsumexp(emp_in, dim=2)
                with self.assertRaises(RuntimeError):
                    torch.logsumexp(torch.ones(2, 2, device=dev), dim=(0, 0))

    def test_quantile_and_nanquantile_scalar_dim0(self):
        x = torch.tensor([2.0]).squeeze()
        self.assertEqual(tuple(torch.quantile(x, 0.5, dim=0).shape), ())
        self.assertEqual(tuple(torch.nanquantile(x, 0.5, dim=0).shape), ())

    def test_gumbel_preserves_scalar_singleton_and_cuda_device(self):
        scalar = Gumbel(torch.tensor(0.0), torch.tensor(1.0))
        single = Gumbel(torch.zeros(1, 1), torch.ones(1, 1))
        self.assertEqual(tuple(scalar.sample(()).shape), ())
        self.assertEqual(tuple(single.batch_shape), (1, 1))
        self.assertEqual(tuple(single.sample((3,)).shape), (3, 1, 1))
        if jt.has_cuda:
            loc_c = torch.zeros(1, 1, device="cuda:0")
            scale_c = torch.ones(1, 1, device="cuda:0")
            with jt.flag_scope(use_cuda=0):
                out_c = Gumbel(loc_c, scale_c).rsample((2,))
            self.assertEqual(tuple(out_c.shape), (2, 1, 1))
            self.assertEqual(out_c.device, loc_c.device)


class TestUnbatchedNnOpsOptimAndSpectralRegressions(unittest.TestCase):
    def test_unbatched_conv_pool_values_indices_and_pixel_shuffle(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                x2 = torch.arange(1, 7, dtype=torch.float32, device=dev).reshape(2, 3, 1)
                c2_dw = nn.Conv2d(2, 2, 1, groups=2).to(dev)
                self.assertTrue(
                    torch.allclose(c2_dw(x2), c2_dw(x2.unsqueeze(0)).squeeze(0), atol=1e-5)
                )
                self.assertEqual(tuple(nn.MaxPool2d(1)(x2).shape), (2, 3, 1))
                self.assertEqual(tuple(nn.AvgPool2d(1)(x2).shape), (2, 3, 1))

                x1 = torch.arange(1, 7, dtype=torch.float32, device=dev).reshape(2, 3)
                c1 = nn.Conv1d(2, 3, 2).to(dev)
                self.assertTrue(
                    torch.allclose(c1(x1), c1(x1.unsqueeze(0)).squeeze(0), atol=1e-5)
                )

                # Unbatched Conv3d, AvgPool3d, MaxPool3d values and indices
                x3_4d = torch.arange(1, 19, dtype=torch.float32, device=dev).reshape(1, 2, 3, 3)
                c3 = nn.Conv3d(1, 2, (2, 2, 2)).to(dev)
                self.assertTrue(
                    torch.allclose(c3(x3_4d), c3(x3_4d.unsqueeze(0)).squeeze(0), atol=1e-5)
                )

                ap3 = nn.AvgPool3d((2, 2, 2))
                self.assertTrue(
                    torch.allclose(ap3(x3_4d), ap3(x3_4d.unsqueeze(0)).squeeze(0), atol=1e-5)
                )

                mp3 = nn.MaxPool3d((2, 2, 2), return_indices=True)
                v_unb, idx_unb = mp3(x3_4d)
                v_bat, idx_bat = mp3(x3_4d.unsqueeze(0))
                self.assertEqual(tuple(v_unb.shape), (1, 1, 1, 1))
                self.assertEqual(tuple(idx_unb.shape), (1, 1, 1, 1))
                self.assertTrue(torch.allclose(v_unb, v_bat.squeeze(0), atol=1e-5))
                self.assertEqual(idx_unb.tolist(), idx_bat.squeeze(0).tolist())

                # Native unbatched 4-D max_pool3d directly via jittor.nn
                with jt.flag_scope(use_cuda=1 if dev == "cuda" else 0):
                    nx3 = jt.arange(1, 19, dtype="float32").reshape((1, 2, 3, 3))
                    nv, ni = jt.nn.max_pool3d(nx3, (2, 2, 2), return_indices=True)
                    bv, bi = jt.nn.max_pool3d(nx3.unsqueeze(0), (2, 2, 2), return_indices=True)
                    self.assertEqual(tuple(nv.shape), (1, 1, 1, 1))
                    self.assertEqual(nv.tolist(), bv.squeeze(0).tolist())
                    self.assertEqual(ni.tolist(), bi.squeeze(0).tolist())

                ps = torch.arange(16, dtype=torch.float32, device=dev).reshape(4, 2, 2)
                self.assertEqual(tuple(nn.PixelShuffle(2)(ps).shape), (1, 4, 4))

    def test_softmax_empty_axis_and_unbatched_losses(self):
        x_empty = torch.empty(2, 0, device="cpu")
        self.assertEqual(tuple(F.softmax(x_empty, dim=-1).shape), (2, 0))
        self.assertEqual(tuple(F.log_softmax(x_empty, dim=-1).shape), (2, 0))

        for dev in _DEVICES:
            with self.subTest(device=dev):
                v = torch.tensor([1.0, 2.0], device=dev)
                self.assertEqual(
                    tuple(F.cosine_embedding_loss(v, v, torch.tensor(1.0, device=dev), reduction="none").shape),
                    (),
                )
                self.assertEqual(
                    tuple(F.kl_div(torch.tensor(-1.0, device=dev), torch.tensor(0.5, device=dev), reduction="batchmean").shape),
                    (),
                )

                # Reachable unbatched CTC: T=2, C=2, uniform log_probs=-log(2), target=[1].
                # Valid paths: (blank,1), (1,blank), (1,1) -> 3 * 0.25 = 0.75 -> loss = -log(0.75).
                lp = torch.full((2, 2), -math.log(2.0), device=dev, requires_grad=True)
                ctc = F.ctc_loss(lp, torch.tensor([1]), torch.tensor(2), torch.tensor(1), reduction="none")
                self.assertEqual(tuple(ctc.shape), ())
                self.assertAlmostEqual(ctc.item(), -math.log(0.75), places=5)
                g_lp, = torch.autograd.grad(ctc, lp)
                # PyTorch LossCTC backward: dL/d(lp) = exp(lp) - posterior
                # = [0.5 - 1/3, 0.5 - 2/3] = [1/6, -1/6].
                self.assertAlmostEqual(g_lp[0, 0].item(), 1.0 / 6.0, places=5)
                self.assertAlmostEqual(g_lp[0, 1].item(), -1.0 / 6.0, places=5)
                self.assertAlmostEqual(g_lp[1, 0].item(), 1.0 / 6.0, places=5)
                self.assertAlmostEqual(g_lp[1, 1].item(), -1.0 / 6.0, places=5)

                # Unreachable target (T=1 < S=2): +inf without zero_infinity, 0 + zero grad with zero_infinity.
                lp_short = torch.full((1, 3), -math.log(3.0), device=dev, requires_grad=True)
                ctc_inf = F.ctc_loss(
                    lp_short, torch.tensor([1, 2]), torch.tensor(1), torch.tensor(2),
                    reduction="none", zero_infinity=False,
                )
                self.assertTrue(math.isinf(ctc_inf.item()) and ctc_inf.item() > 0)
                ctc_zero = F.ctc_loss(
                    lp_short, torch.tensor([1, 2]), torch.tensor(1), torch.tensor(2),
                    reduction="none", zero_infinity=True,
                )
                self.assertEqual(ctc_zero.item(), 0.0)
                g_short, = torch.autograd.grad(ctc_zero, lp_short)
                self.assertEqual(g_short.tolist(), [[0.0, 0.0, 0.0]])

                # Zero input_length edge cases: (T=0, S=0) -> 0.0; (T=0, S=1) -> +inf / 0.0.
                lp_z = torch.full((1, 2), -math.log(2.0), device=dev, requires_grad=True)
                ctc_00 = F.ctc_loss(lp_z, torch.tensor([], dtype=torch.int64), torch.tensor(0), torch.tensor(0), reduction="none")
                self.assertEqual(ctc_00.item(), 0.0)
                ctc_01_inf = F.ctc_loss(lp_z, torch.tensor([1]), torch.tensor(0), torch.tensor(1), reduction="none", zero_infinity=False)
                self.assertTrue(math.isinf(ctc_01_inf.item()) and ctc_01_inf.item() > 0)
                ctc_01_zero = F.ctc_loss(lp_z, torch.tensor([1]), torch.tensor(0), torch.tensor(1), reduction="none", zero_infinity=True)
                self.assertEqual(ctc_01_zero.item(), 0.0)
                g_z, = torch.autograd.grad(ctc_01_zero, lp_z)
                self.assertEqual(g_z.tolist(), [[0.0, 0.0]])

    def test_sgd_maximize_parameter_dict_order_and_sequential_lr(self):
        from jittor.compat.fsdp2.optimizer import _sgd_update_for_param

        for dev in _DEVICES:
            with self.subTest(device=dev):
                # Direct constructor maximize=True (default fused=None)
                p_direct = nn.Parameter(torch.ones(1, device=dev))
                opt_direct = torch.optim.SGD([p_direct], lr=0.1, maximize=True)
                self.assertTrue(opt_direct.param_groups[0]["maximize"])
                p_direct.grad = torch.ones_like(p_direct)
                opt_direct.step()
                self.assertAlmostEqual(p_direct.item(), 1.1, places=5)

                # Param-group override maximize=True with default fused=None
                p_pg = nn.Parameter(torch.ones(1, device=dev))
                opt_pg = torch.optim.SGD([{"params": [p_pg], "maximize": True}], lr=0.1)
                p_pg.grad = torch.ones_like(p_pg)
                opt_pg.step()
                self.assertAlmostEqual(p_pg.item(), 1.1, places=5)

                # FSDP2 sharded SGD update path honors maximize=True
                p_shard = nn.Parameter(torch.ones(2, device=dev))
                opt_fsdp = torch.optim.SGD([p_shard], lr=0.1, maximize=True)
                updated_shard, _ = _sgd_update_for_param(
                    opt_fsdp, opt_fsdp.param_groups[0], None, None,
                    p_shard, torch.ones_like(p_shard), None, index=0,
                )
                self.assertAlmostEqual(updated_shard[0].item(), 1.1, places=5)

        bank = nn.ParameterDict({"z": torch.zeros(1), "a": torch.zeros(1)})
        self.assertEqual(list(bank.keys()), ["a", "z"])
        opt = torch.optim.SGD(bank.parameters(), lr=0.1, momentum=0.9)
        opt.load_state_dict({
            "param_groups": [{"params": [0, 1], "lr": 0.1, "momentum": 0.9}],
            "state": {
                0: {"momentum_buffer": torch.tensor([1.0])},
                1: {"momentum_buffer": torch.tensor([2.0])},
            },
        })
        self.assertEqual(opt.state[bank["a"]]["momentum_buffer"].item(), 1.0)

        # SequentialLR: reset child schedulers before activating first, step across milestone, checkpoint restore
        p2 = nn.Parameter(torch.ones(1))
        opt2 = torch.optim.SGD([p2], lr=1.0)
        first = MultiplicativeLR(opt2, lambda _: 0.5)
        second = LinearLR(opt2, start_factor=0.25, total_iters=4)
        schedule = SequentialLR(opt2, [first, second], milestones=[3])
        observed = [schedule.get_last_lr()[0]]
        saved_opt = None
        saved_sched = None
        for step_idx in range(5):
            schedule.step()
            observed.append(schedule.get_last_lr()[0])
            if step_idx == 1:
                saved_opt = opt2.state_dict()
                saved_sched = schedule.state_dict()
        expected = [1.0, 0.5, 0.25, 0.25, 0.4375, 0.625]
        for got, exp in zip(observed, expected):
            self.assertAlmostEqual(got, exp, places=6)

        # Resume from checkpoint saved before milestone
        p3 = nn.Parameter(torch.ones(1))
        opt3 = torch.optim.SGD([p3], lr=1.0)
        s3_a = MultiplicativeLR(opt3, lambda _: 0.5)
        s3_b = LinearLR(opt3, start_factor=0.25, total_iters=4)
        sched3 = SequentialLR(opt3, [s3_a, s3_b], milestones=[3])
        opt3.load_state_dict(saved_opt)
        sched3.load_state_dict(saved_sched)
        resumed = []
        for _ in range(3):
            sched3.step()
            resumed.append(sched3.get_last_lr()[0])
        for got, exp in zip(resumed, expected[3:]):
            self.assertAlmostEqual(got, exp, places=6)

    def test_rmsnorm_syncbn_dropout2d_weight_norm_trapezoid_and_stft(self):
        for dev in _DEVICES:
            with self.subTest(device=dev):
                # RMSNorm default eps uses compute dtype (FP32 for FP16/BF16, FP64 for FP64)
                for dt, eps_ref in (
                    (torch.float32, torch.finfo(torch.float32).eps),
                    (torch.float16, torch.finfo(torch.float32).eps),
                    (torch.bfloat16, torch.finfo(torch.float32).eps),
                    (torch.float64, torch.finfo(torch.float64).eps),
                ):
                    x = torch.full((1, 4), 1e-4, dtype=dt, device=dev)
                    norm = nn.RMSNorm(4, elementwise_affine=False)
                    expected = 1e-4 / (1e-8 + eps_ref) ** 0.5
                    out = norm(x)
                    self.assertEqual(out.dtype, dt)
                    tol = 2e-2 if dt in (torch.float16, torch.bfloat16) else 1e-5
                    self.assertAlmostEqual(out[0, 0].item(), expected, delta=tol)
                    out_none = nn.RMSNorm(4, eps=None, elementwise_affine=False)(x)
                    self.assertAlmostEqual(out_none[0, 0].item(), expected, delta=tol)

                # SyncBatchNorm momentum=None cumulative average + checkpoint continuity + legacy load
                sbn_cont = nn.SyncBatchNorm(1, momentum=None).to(dev)
                b1 = torch.tensor([[1.0], [3.0]], device=dev)
                b2 = torch.tensor([[5.0], [7.0]], device=dev)
                b3 = torch.tensor([[13.0], [15.0]], device=dev)
                sbn_cont(b1)
                sbn_cont(b2)
                self.assertAlmostEqual(sbn_cont.running_mean.item(), 4.0, places=5)
                sd = {k: v.detach().clone() for k, v in sbn_cont.state_dict().items()}
                self.assertIn("num_batches_tracked", sd)
                sbn_cont(b3)

                sbn_resumed = nn.SyncBatchNorm(1, momentum=None).to(dev)
                sbn_resumed.load_state_dict(sd, strict=True)
                sbn_resumed(b3)
                self.assertAlmostEqual(
                    sbn_resumed.running_mean.item(), sbn_cont.running_mean.item(), places=5
                )
                self.assertAlmostEqual(
                    sbn_resumed.running_var.item(), sbn_cont.running_var.item(), places=5
                )

                legacy_sd = {k: v for k, v in sd.items() if k != "num_batches_tracked"}
                sbn_legacy = nn.SyncBatchNorm(1, momentum=None).to(dev)
                sbn_legacy.load_state_dict(legacy_sd, strict=True)

                # Native jt.nn.BatchNorm(momentum=None) also persists num_batches_tracked
                with jt.flag_scope(use_cuda=1 if dev == "cuda" else 0):
                    nbn_cont = jt.nn.BatchNorm(1, momentum=None)
                    nb1 = jt.array([[1.0], [3.0]])
                    nb2 = jt.array([[5.0], [7.0]])
                    nb3 = jt.array([[13.0], [15.0]])
                    nbn_cont(nb1)
                    nbn_cont(nb2)
                    nsd = {k: v.clone() for k, v in nbn_cont.state_dict().items()}
                    self.assertIn("num_batches_tracked", nsd)
                    nbn_cont(nb3)
                    nbn_resumed = jt.nn.BatchNorm(1, momentum=None)
                    nbn_resumed.load_state_dict(nsd)
                    nbn_resumed(nb3)
                    self.assertAlmostEqual(
                        nbn_resumed.running_mean.item(), nbn_cont.running_mean.item(), places=5
                    )
                    self.assertAlmostEqual(
                        nbn_resumed.running_var.item(), nbn_cont.running_var.item(), places=5
                    )

                # Dropout / Dropout2d inplace guard, eval/p=0 skip, view writeback, p=1 & half dtypes
                leaf = torch.ones(2, 3, 4, 4, device=dev, requires_grad=True)
                with self.assertRaises(RuntimeError):
                    nn.Dropout2d(p=0.5, inplace=True)(leaf)
                with self.assertRaises(RuntimeError):
                    nn.Dropout(p=0.5, inplace=True)(leaf)
                # Eval mode and p=0 skip inplace write even on trainable leaf
                self.assertIs(nn.Dropout2d(p=0.5, inplace=True).eval()(leaf), leaf)
                self.assertIs(nn.Dropout2d(p=0.0, inplace=True)(leaf), leaf)
                self.assertIs(nn.Dropout(p=0.5, inplace=True).eval()(leaf), leaf)
                self.assertIs(nn.Dropout(p=0.0, inplace=True)(leaf), leaf)

                # Non-leaf view writeback on non-grad storage
                base = torch.ones(2, 3, 4, 4, device=dev)
                view = base[0:1]
                nn.Dropout2d(p=1.0, inplace=True)(view)
                self.assertTrue(bool((base[0:1] == 0).all().item()))
                self.assertTrue(bool((base[1:2] == 1).all().item()))

                # Dropout2d(p=1) preserves dtype & autograd graph across FP32/FP16/BF16
                for dt in (torch.float32, torch.float16, torch.bfloat16):
                    x_d = torch.ones(1, 2, 2, 2, dtype=dt, device=dev, requires_grad=True)
                    y_d = nn.Dropout2d(p=1.0)(x_d)
                    self.assertEqual(y_d.dtype, dt)
                    self.assertTrue(y_d.requires_grad)
                    g_d, = torch.autograd.grad(y_d.sum(), x_d)
                    self.assertEqual(g_d.dtype, dt)
                    self.assertTrue(bool((g_d == 0).all().item()))

                d = torch.ones(2, 3, 4, 4, device=dev)
                nn.Dropout2d(p=0.5, inplace=True)(d)
                self.assertTrue(bool((d != 1).all().item()))

                layer = weight_norm(nn.Linear(2, 1, bias=False).to(dev))
                with torch.no_grad():
                    remove_weight_norm(layer)
                self.assertTrue(layer.weight.is_leaf)
                self.assertTrue(layer.weight.requires_grad)

                # Trapezoid: general, x.ndim > y.ndim, x.ndim < y.ndim singleton, 1D len error, single-point
                y = torch.ones(2, 2, 3, device=dev)
                gx = torch.tensor([[0.0, 1.0, 3.0], [0.0, 2.0, 5.0]], device=dev)
                self.assertEqual(torch.trapezoid(y, gx).tolist(), [[3.0, 5.0], [3.0, 5.0]])

                y_hi = torch.ones(2, 3, device=dev)
                x_hi = torch.arange(24, dtype=torch.float32, device=dev).reshape(4, 2, 3)
                r_hi = torch.trapezoid(y_hi, x_hi, dim=0)
                self.assertEqual(tuple(r_hi.shape), (2, 3))
                self.assertEqual(r_hi.tolist(), [[18.0, 18.0, 18.0], [18.0, 18.0, 18.0]])

                y_lo = torch.ones(1, 2, 3, device=dev)
                x_lo = torch.ones(2, 3, device=dev)
                self.assertEqual(tuple(torch.trapezoid(y_lo, x_lo, dim=0).shape), (2, 3))
                y_lo2 = torch.ones(2, 1, 3, device=dev)
                x_lo2 = torch.ones(1, 3, device=dev)
                self.assertEqual(tuple(torch.trapezoid(y_lo2, x_lo2, dim=1).shape), (2, 3))

                with self.assertRaises(RuntimeError):
                    torch.trapezoid(torch.ones(2, 3, device=dev), torch.ones(4, device=dev), dim=-1)

                y_sp = torch.ones(2, 1, device=dev, requires_grad=True)
                r_sp = torch.trapezoid(y_sp, dim=-1)
                self.assertEqual(tuple(r_sp.shape), (2,))
                self.assertEqual(torch.device(str(r_sp.device)).type, dev)
                self.assertTrue(r_sp.requires_grad)
                g_sp, = torch.autograd.grad(r_sp.sum(), y_sp)
                self.assertEqual(g_sp.tolist(), [[0.0], [0.0]])
                out_sp = torch.full((2,), 9.0, device=dev)
                ret_sp = torch.trapezoid(torch.ones(2, 1, device=dev), dim=-1, out=out_sp)
                self.assertIs(ret_sp, out_sp)
                self.assertEqual(out_sp.tolist(), [0.0, 0.0])

                # STFT / ISTFT round-trip numerical accuracy
                t_grid = torch.arange(32, dtype=torch.float32, device=dev)
                sig = torch.sin(t_grid * (2.0 * math.pi / 8.0)) + 0.5 * torch.cos(t_grid * (2.0 * math.pi / 4.0))
                win = torch.hann_window(8, device=dev)
                spec = torch.stft(sig, 8, hop_length=4, win_length=8, window=win, center=True, return_complex=True)
                rec = torch.istft(spec, 8, hop_length=4, win_length=8, window=win, center=True, length=32)
                self.assertEqual(spec.device, sig.device)
                self.assertEqual(rec.device, sig.device)
                self.assertTrue(torch.allclose(rec, sig, atol=1e-4))

        if jt.has_cuda:
            t_grid = torch.arange(32, dtype=torch.float32, device="cuda:0")
            wav = torch.sin(t_grid * (2.0 * math.pi / 8.0))
            with jt.flag_scope(use_cuda=0):
                spec = torch.stft(wav, 8, center=False, return_complex=True)
                rec = torch.istft(spec, 8, center=False, length=32)
            self.assertEqual(spec.device, wav.device)
            self.assertEqual(rec.device, wav.device)
            self.assertTrue(torch.allclose(rec, wav, atol=1e-4))

    def test_empty_kv_attention_and_parametrizations(self):
        from torch.nn.utils import parametrize, parametrizations

        class TimesTwo(nn.Module):
            def forward(self, weight):
                return 2 * weight

            def right_inverse(self, value):
                return value / 2

        class AddOne(nn.Module):
            def forward(self, weight):
                return weight + 1

            def right_inverse(self, value):
                return value - 1

        class BadShape(nn.Module):
            def forward(self, weight):
                return weight.reshape(-1)

        class BadDtype(nn.Module):
            def forward(self, weight):
                return weight.to(torch.float32)

        class ModeAware(nn.Module):
            def forward(self, weight):
                return weight * (2.0 if self.training else 3.0)

        for dev in _DEVICES:
            with self.subTest(device=dev):
                # Empty key/value sequences in MultiheadAttention and SDPA (including mask & GQA).
                mha = nn.MultiheadAttention(4, 2, batch_first=True, device=dev).to(dev)
                with torch.no_grad():
                    mha.out_proj.bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0], device=dev))
                q = torch.ones(1, 2, 4, device=dev, requires_grad=True)
                kv = torch.empty(1, 0, 4, device=dev)
                for need_weights in (True, False):
                    y, w = mha(q, kv, kv, need_weights=need_weights)
                    self.assertEqual(y.tolist(), [[[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]]])
                    if need_weights:
                        self.assertEqual(tuple(w.shape), (1, 2, 0))
                    else:
                        self.assertIsNone(w)
                    g, = torch.autograd.grad(y.sum(), q)
                    self.assertEqual(g.tolist(), [[[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])

                qs = torch.ones(1, 2, 2, 2, device=dev, requires_grad=True)
                kvs = torch.empty(1, 2, 0, 2, device=dev)
                ys = F.scaled_dot_product_attention(qs, kvs, kvs)
                self.assertEqual(ys.tolist(), [[[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]])
                gs, = torch.autograd.grad(ys.sum(), qs)
                self.assertEqual(gs.tolist(), [[[[0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]]])

                # Empty KV with explicit attn_mask and GQA (H_q=4, H_kv=2)
                qg = torch.ones(1, 4, 2, 2, device=dev, requires_grad=True)
                kvg = torch.empty(1, 2, 0, 2, device=dev)
                mask_f = torch.empty(1, 1, 2, 0, device=dev)
                yg = F.scaled_dot_product_attention(qg, kvg, kvg, attn_mask=mask_f, enable_gqa=True)
                self.assertEqual(tuple(yg.shape), (1, 4, 2, 2))
                self.assertTrue(bool((yg == 0).all().item()))
                gg, = torch.autograd.grad(yg.sum(), qg)
                self.assertTrue(bool((gg == 0).all().item()))
                if dev == "cuda":
                    jt.sync_all(True)

                # parametrizations.weight_norm preserves float64 without underflow NaN.
                x64 = torch.tensor([[1.0, 2.0]], device=dev, dtype=torch.float64)
                lin0 = nn.Linear(2, 1, bias=False, device=dev, dtype=torch.float64).to(dev)
                with torch.no_grad():
                    lin0.weight.copy_(torch.tensor([[3.0, 4.0]], device=dev, dtype=torch.float64))
                parametrizations.weight_norm(lin0)
                self.assertEqual([p.dtype for p in lin0.parameters()], [torch.float64, torch.float64])

                lin_tiny = nn.Linear(2, 1, bias=False, device=dev, dtype=torch.float64).to(dev)
                with torch.no_grad():
                    lin_tiny.weight.copy_(torch.tensor([[3e-50, 4e-50]], device=dev, dtype=torch.float64))
                parametrizations.weight_norm(lin_tiny, dim=None)
                self.assertEqual([p.dtype for p in lin_tiny.parameters()], [torch.float64, torch.float64])
                self.assertEqual(lin_tiny.weight.dtype, torch.float64)
                out_tiny = lin_tiny(x64).item()
                self.assertAlmostEqual(out_tiny / 1.1e-49, 1.0, places=6)

                # Validation before mutation when unsafe=False (shape & dtype)
                lin_bad = nn.Linear(2, 1, bias=False, device=dev, dtype=torch.float64).to(dev)
                p_bad = lin_bad.weight
                with self.assertRaises(ValueError):
                    parametrize.register_parametrization(lin_bad, "weight", BadShape())
                self.assertFalse(parametrize.is_parametrized(lin_bad))
                self.assertIs(lin_bad.weight, p_bad)
                with self.assertRaises(ValueError):
                    parametrize.register_parametrization(lin_bad, "weight", BadDtype())
                self.assertFalse(parametrize.is_parametrized(lin_bad))
                self.assertIs(lin_bad.weight, p_bad)

                # Host training state inheritance (eval -> parametrization starts in eval)
                lin_eval = nn.Linear(2, 1, bias=False, device=dev).to(dev)
                with torch.no_grad():
                    lin_eval.weight.copy_(torch.tensor([[1.0, 2.0]], device=dev))
                lin_eval.eval()
                parametrize.register_parametrization(lin_eval, "weight", ModeAware())
                self.assertFalse(lin_eval.parametrizations.weight[0].training)
                self.assertEqual(lin_eval.weight.tolist(), [[3.0, 6.0]])

                # Identity preservation across registration, append, and removal (leave_parametrized=True)
                lin_p = nn.Linear(2, 1, bias=False, device=dev, dtype=torch.float64).to(dev)
                with torch.no_grad():
                    lin_p.weight.copy_(torch.tensor([[6.0, 8.0]], device=dev, dtype=torch.float64))
                p_orig = lin_p.weight
                opt = torch.optim.SGD(lin_p.parameters(), lr=0.125)
                parametrize.register_parametrization(lin_p, "weight", TimesTwo())
                self.assertTrue(parametrize.is_parametrized(lin_p, "weight"))
                self.assertEqual(sorted(lin_p.state_dict()), ["parametrizations.weight.original"])
                # right_inverse initialized original to [3.0, 4.0], so weight is still [6.0, 8.0]
                self.assertAlmostEqual(lin_p(x64).item(), 22.0, places=6)
                # Append invalid parametrization must fail without mutating plist
                with self.assertRaises(ValueError):
                    parametrize.register_parametrization(lin_p, "weight", BadShape())
                self.assertEqual(len(lin_p.parametrizations.weight), 1)
                # Append valid parametrization without rewriting existing original:
                # original stays [3.0, 4.0] -> TimesTwo -> [6.0, 8.0] -> AddOne -> [7.0, 9.0] -> 7*1+9*2 = 25.0
                parametrize.register_parametrization(lin_p, "weight", AddOne())
                self.assertEqual(len(lin_p.parametrizations.weight), 2)
                self.assertAlmostEqual(lin_p(x64).item(), 25.0, places=6)
                # Remove with leave_parametrized=True preserves exact Parameter identity for optimizer
                parametrize.remove_parametrizations(lin_p, "weight", leave_parametrized=True)
                self.assertFalse(parametrize.is_parametrized(lin_p))
                self.assertIs(lin_p.weight, p_orig)
                self.assertEqual(lin_p.weight.tolist(), [[7.0, 9.0]])
                loss = lin_p(x64).sum()
                loss.backward()
                opt.step()
                self.assertAlmostEqual(lin_p.weight[0, 0].item(), 7.0 - 0.125, places=6)

                # Shape-changing right_inverse keeps single Parameter identity across register & remove
                class ReshapeParam(nn.Module):
                    def forward(self, z):
                        return z.reshape(1, 2)
                    def right_inverse(self, w):
                        return w.reshape(2)

                lin_s = nn.Linear(2, 1, bias=False, device=dev, dtype=torch.float64).to(dev)
                with torch.no_grad():
                    lin_s.weight.copy_(torch.tensor([[2.0, 5.0]], device=dev, dtype=torch.float64))
                p_shape = lin_s.weight
                parametrize.register_parametrization(lin_s, "weight", ReshapeParam())
                self.assertIs(lin_s.parametrizations.weight.original, p_shape)
                self.assertEqual(tuple(p_shape.shape), (2,))
                parametrize.remove_parametrizations(lin_s, "weight", leave_parametrized=True)
                self.assertIs(lin_s.weight, p_shape)
                self.assertEqual(tuple(lin_s.weight.shape), (1, 2))
                self.assertEqual(lin_s.weight.tolist(), [[2.0, 5.0]])

                # Additional re-review edge cases:
                # 1. aminmax(out=...) writes into provided pair and rejects mismatched dtype
                lo_out = torch.empty((), device=dev)
                hi_out = torch.empty((), device=dev)
                res_mm = torch.aminmax(torch.tensor(3.5, device=dev), dim=0, out=(lo_out, hi_out))
                self.assertIs(res_mm.min, lo_out)
                self.assertIs(res_mm.max, hi_out)
                self.assertAlmostEqual(lo_out.item(), 3.5, places=5)
                self.assertAlmostEqual(hi_out.item(), 3.5, places=5)
                with self.assertRaises(RuntimeError):
                    torch.aminmax(
                        torch.tensor(3.5, device=dev),
                        dim=0,
                        out=(torch.empty((), dtype=torch.int64, device=dev),
                             torch.empty((), dtype=torch.int64, device=dev)),
                    )

                # 2. trapezoid single-point inf -> 0.0, int -> float promotion, mismatched singleton x raises
                y_inf = torch.tensor([float("inf")], device=dev)
                x_one = torch.tensor([0.0], device=dev)
                self.assertEqual(torch.trapezoid(y_inf, x=x_one).item(), 0.0)
                trap_i = torch.trapezoid(torch.tensor([2], device=dev), torch.tensor([3], device=dev))
                self.assertEqual(trap_i.dtype, torch.get_default_dtype())
                self.assertEqual(trap_i.item(), 0.0)
                trap_mix = torch.trapezoid(
                    torch.tensor([2], dtype=torch.int64, device=dev),
                    torch.tensor([3.0], dtype=torch.float16, device=dev),
                )
                self.assertEqual(trap_mix.dtype, torch.float16)
                trap_empty = torch.trapezoid(torch.empty((0,), dtype=torch.int64, device=dev))
                self.assertEqual(trap_empty.dtype, torch.int64)
                trap_fp16 = torch.trapezoid(torch.tensor([0.0, 40000.0, 0.0], dtype=torch.float16, device=dev))
                self.assertEqual(trap_fp16.dtype, torch.float16)
                self.assertEqual(float(trap_fp16.item()), 40000.0)
                with self.assertRaises(Exception):
                    torch.trapezoid(torch.ones((3, 2, 3), device=dev), x=torch.ones((2, 3), device=dev), dim=0)

                # 3. logsumexp respects default dtype float64 on int input, preserves fp16/bf16 on 0-D, scalar +-inf grad is NaN
                prev_dt = torch.get_default_dtype()
                try:
                    torch.set_default_dtype(torch.float64)
                    lse_i = torch.logsumexp(torch.tensor([1, 2], dtype=torch.int64, device=dev), dim=0)
                    self.assertEqual(lse_i.dtype, torch.float64)
                finally:
                    torch.set_default_dtype(prev_dt)
                for half_dt in (torch.float16, torch.bfloat16):
                    h0 = torch.tensor(1.5, dtype=half_dt, device=dev)
                    self.assertEqual(torch.logsumexp(h0, dim=0).dtype, half_dt)
                for inf_val in (float("inf"), float("-inf")):
                    s_inf = torch.tensor(inf_val, device=dev, requires_grad=True)
                    g_inf, = torch.autograd.grad(torch.logsumexp(s_inf, dim=0), s_inf)
                    self.assertTrue(math.isnan(g_inf.item()))

                # 4. SequentialLR preserves resumed child progress and nested SequentialLR milestone timing
                p_lr = torch.nn.Parameter(torch.ones(1, device=dev))
                opt_lr = torch.optim.SGD([p_lr], lr=1.0)
                opt_lr.param_groups[0]["initial_lr"] = 1.0
                s1 = torch.optim.lr_scheduler.LambdaLR(opt_lr, lr_lambda=lambda e: 0.5 ** e, last_epoch=4)
                s2 = torch.optim.lr_scheduler.ConstantLR(opt_lr, factor=1.0, total_iters=2)
                seq = torch.optim.lr_scheduler.SequentialLR(opt_lr, [s1, s2], milestones=[10])
                self.assertEqual(s1.last_epoch, 5)
                self.assertAlmostEqual(seq.get_last_lr()[0], 0.03125, places=6)

                p_nest = torch.nn.Parameter(torch.ones(1, device=dev))
                opt_nest = torch.optim.SGD([p_nest], lr=1.0)
                inner_a = torch.optim.lr_scheduler.ConstantLR(opt_nest, factor=0.5, total_iters=10)
                inner_b = torch.optim.lr_scheduler.ConstantLR(opt_nest, factor=0.1, total_iters=10)
                inner_seq = torch.optim.lr_scheduler.SequentialLR(opt_nest, [inner_a, inner_b], milestones=[2])
                outer_b = torch.optim.lr_scheduler.ConstantLR(opt_nest, factor=0.01, total_iters=10)
                outer_seq = torch.optim.lr_scheduler.SequentialLR(opt_nest, [inner_seq, outer_b], milestones=[5])
                self.assertAlmostEqual(outer_seq.get_last_lr()[0], 0.5, places=6)
                outer_seq.step()
                self.assertAlmostEqual(outer_seq.get_last_lr()[0], 0.1, places=6)

                # 5. Native bare 0-D bool indexing adds selection axis
                jv = jt.array([1.0, 2.0, 3.0])
                self.assertEqual(tuple(jv[jt.array(True)].shape), (1, 3))
                self.assertEqual(tuple(jv[jt.array(False)].shape), (0, 3))

                # 6. Parametrization safe append validates forward(current) then right_inverse(fwd)
                class ExpLogParam(nn.Module):
                    def forward(self, z):
                        return torch.exp(z)
                    def right_inverse(self, w):
                        if bool((w <= 0).any().item()):
                            raise ValueError("log requires positive values")
                        return torch.log(w)

                class BadInvShape(nn.Module):
                    def forward(self, z):
                        return z
                    def right_inverse(self, w):
                        return w.reshape(-1)

                lin_neg = nn.Linear(2, 1, bias=False, device=dev, dtype=torch.float64).to(dev)
                with torch.no_grad():
                    lin_neg.weight.copy_(torch.tensor([[-1.0, -2.0]], device=dev, dtype=torch.float64))
                parametrize.register_parametrization(lin_neg, "weight", TimesTwo())
                parametrize.register_parametrization(lin_neg, "weight", ExpLogParam())
                self.assertEqual(len(lin_neg.parametrizations.weight), 2)
                with self.assertRaises(ValueError):
                    parametrize.register_parametrization(lin_neg, "weight", BadInvShape())

                class CastToDoubleInv(nn.Module):
                    def forward(self, z):
                        return z.float()
                    def right_inverse(self, w):
                        return w.double()

                lin_unsafe = nn.Linear(2, 1, bias=False, device=dev, dtype=torch.float32).to(dev)
                with self.assertRaises(ValueError):
                    parametrize.register_parametrization(lin_unsafe, "weight", CastToDoubleInv(), unsafe=True)

                # 7. CTC unreachable sample grad is NaN (zero_infinity=False) / 0 (zero_infinity=True),
                # and NaN in an unused class does not contaminate finite forward loss.
                lp_unreach = torch.full((1, 3), -math.log(3.0), device=dev, requires_grad=True)
                tgt_unreach = torch.tensor([1, 2], dtype=torch.long, device=dev)
                loss_unreach = F.ctc_loss(lp_unreach, tgt_unreach, (1,), (2,), zero_infinity=False)
                self.assertTrue(math.isinf(loss_unreach.item()) and loss_unreach.item() > 0)
                g_unreach, = torch.autograd.grad(loss_unreach, lp_unreach)
                self.assertTrue(bool(torch.isnan(g_unreach).all().item()))

                lp_zinf = torch.full((1, 3), -math.log(3.0), device=dev, requires_grad=True)
                loss_zinf = F.ctc_loss(lp_zinf, tgt_unreach, (1,), (2,), zero_infinity=True)
                self.assertEqual(loss_zinf.item(), 0.0)
                g_zinf, = torch.autograd.grad(loss_zinf, lp_zinf)
                self.assertEqual(g_zinf.tolist(), [[0.0, 0.0, 0.0]])

                lp_unused_nan = torch.tensor([[-0.5, -0.5, float("nan")]], device=dev, requires_grad=True)
                loss_fin = F.ctc_loss(lp_unused_nan, torch.tensor([1], dtype=torch.long, device=dev), (1,), (1,))
                self.assertTrue(math.isfinite(loss_fin.item()))

                # Initial unreachable states (t=0, s>=2) must not read NaN emissions.
                lp_blank_nan = torch.tensor([[float("nan"), -0.5, -0.5]], device=dev)
                loss_b_nan = F.ctc_loss(lp_blank_nan, torch.tensor([1], dtype=torch.long, device=dev), (1,), (1,))
                self.assertAlmostEqual(loss_b_nan.item(), 0.5, places=5)

                # Buffer persistence preservation on parametrize + remove
                class BufHolder(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.register_buffer("keep", torch.ones(2, device=dev), persistent=True)
                        self.register_buffer("temp", torch.ones(2, device=dev), persistent=False)

                holder = BufHolder()
                parametrize.register_parametrization(holder, "keep", TimesTwo())
                parametrize.register_parametrization(holder, "temp", TimesTwo())
                self.assertIn("parametrizations.keep.original", holder.state_dict())
                self.assertNotIn("parametrizations.temp.original", holder.state_dict())
                parametrize.remove_parametrizations(holder, "keep", leave_parametrized=True)
                parametrize.remove_parametrizations(holder, "temp", leave_parametrized=False)
                self.assertIn("keep", holder.state_dict())
                self.assertNotIn("temp", holder.state_dict())


if __name__ == "__main__":
    unittest.main()
