"""torch.optim.AdamW takes the fused list update on CUDA by default.

torch's default AdamW (fused=None, foreach=None) is a multi-tensor kernel on
CUDA. The per-parameter update here built about ten graph nodes per tensor,
and on a 450-tensor diffusers UNet that step alone outweighed the forward:
ddpm training went 210.7 -> 105.6 ms a step with the fused update. What the
fused path must preserve is the answer, and the caller's choice to opt out.
"""

import unittest
from unittest.mock import patch

import numpy as np
import torch

import jittor as jt
from _helpers import capability as _test_capability


def _train(fused=None, steps=4):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(16, 33), torch.nn.GELU(),
                                torch.nn.Linear(33, 4)).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1, fused=fused)
    rng = np.random.RandomState(1)
    for _ in range(steps):
        x = torch.tensor(rng.randn(8, 16).astype("float32"), device="cuda")
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [p.detach().cpu().numpy() for p in model.parameters()]


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestAdamwForeachRounding(unittest.TestCase):
    def test_fp32_division_precedes_fused_parameter_update(self):
        # Native CUDA foreach AdamW, fixed gradient. Step three distinguishes
        # addcdiv's single rounding from both orders of an unfused update.
        expected = [0.8990000486373901, 0.798101007938385, 0.6973028779029846]
        for foreach, size in ((None, 1), (True, 4)):
            with self.subTest(foreach=foreach), jt.flag_scope(use_cuda=1, backend_fallback="error"):
                p = torch.nn.Parameter(torch.ones(size, device="cuda"))
                opt = torch.optim.AdamW([p], lr=0.1, foreach=foreach)
                grad = torch.full_like(p, 399360.)
                for weight in expected:
                    p.grad = grad if foreach is None else grad * 1.
                    if foreach is None:
                        jt.sync_all(True)  # eligible for the eager CUDA kernel
                    opt.step()
                    np.testing.assert_array_equal(p.detach().cpu().numpy(),
                                                  np.full(size, weight, np.float32))


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestAdamwFusedByDefault(unittest.TestCase):
    def setUp(self):
        from jittor.backends.cuda.kernels.optim import fused_adamw_cuda
        self.module = fused_adamw_cuda
        self.calls = []
        original = fused_adamw_cuda._cuda_fused_adamw_updates

        def counted(*args):
            self.calls.append(1)
            return original(*args)

        from jittor._runtime.dispatch import override_kernel
        scope = override_kernel("optim.adamw_fused", "cuda", counted,
                                supports=fused_adamw_cuda._supports)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def test_the_default_is_fused_and_matches_the_per_parameter_update(self):
        with jt.flag_scope(use_cuda=1):
            reference = _train(fused=False)
            self.assertEqual(self.calls, [])
            fused = _train()
        self.assertEqual(len(self.calls), 4)
        for want, got in zip(reference, fused):
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)

    def test_fp32_scalar_addcdiv_rounding(self):
        # Native CUDA AdamW, step one. beta2=0 makes the bias correction
        # exactly one. The second weight nearly cancels the scaled quotient.
        expected = np.array([-0.17151828110218048, -3.6121709854342043e-05,
                             0.02697874791920185, -0.0020318711176514626], dtype=np.float32)
        for options in (dict(foreach=False), dict(fused=False), dict(foreach=False, fused=False)):
            with self.subTest(options=options), jt.flag_scope(use_cuda=1):
                p = torch.nn.Parameter(torch.tensor(
                    [-0.15484733879566193, .017, .01, .015], dtype=torch.float32, device="cuda"))
                opt = torch.optim.AdamW([p], lr=.017, weight_decay=.125,
                                        betas=(.9, 0.), eps=1e-6, **options)
                p.grad = torch.tensor([5., 5., -7., 3.], dtype=p.dtype, device="cuda")
                opt.step()
                np.testing.assert_array_equal(p.detach().cpu().numpy(), expected)
        self.assertEqual(self.calls, [])

    def test_fp32_scalar_first_moment_rounding(self):
        # Native CUDA lerp_ anchors at the old mean or the gradient depending
        # on the FP32 weight. These values distinguish both from a weighted sum.
        with jt.flag_scope(use_cuda=1):
            for beta, expected in ((.9, [1.7195000648498535, -.6786700487136841]),
                                   (.23, [4.986008167266846, -5.3944220542907715])):
                p = torch.nn.Parameter(torch.ones(2, device="cuda"))
                opt = torch.optim.AdamW([p], betas=(beta, .999), foreach=False)
                for g in (.7, -.4, .03, -7.):
                    p.grad = torch.tensor([5., g], device="cuda")
                    opt.step()
                mean = opt.state[p]["exp_avg"]
                self.assertEqual(mean.device.type, "cuda")
                np.testing.assert_array_equal(mean.cpu().numpy(), expected)

    def test_fp32_scalar_second_moment_rounding(self):
        # Native CUDA mul_ then addcmul_ rounds the old contribution and
        # gradient square separately, then fuses scaling the square and adding.
        with jt.flag_scope(use_cuda=1):
            p = torch.nn.Parameter(torch.ones(2, device="cuda"))
            opt = torch.optim.AdamW([p], betas=(.9, .999), foreach=False)
            for g in (.7, -.4):
                p.grad = torch.tensor([g, .1], device="cuda")
                opt.step()
            variance = opt.state[p]["exp_avg_sq"]
            self.assertEqual(variance.device.type, "cuda")
            np.testing.assert_array_equal(variance.cpu().numpy(),
                                          [.0006495100096799433, 1.9990002328995615e-05])

    def test_fp32_scalar_shared_moments_are_updated_in_order(self):
        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            for view in (False, True):
                with self.subTest(view=view):
                    p = torch.nn.Parameter(torch.ones(1, device="cuda"))
                    opt = torch.optim.AdamW([p], foreach=False, betas=(.5, .5))
                    shared = torch.zeros_like(p)
                    opt.state[p]["exp_avg"] = shared
                    opt.state[p]["exp_avg_sq"] = shared.view(1) if view else shared
                    p.grad = torch.full_like(p, 2.)
                    opt.step()
                    # lerp_ stores 1 before mul_ and addcmul_ use that storage.
                    self.assertEqual(shared.item(), 2.5)
                    self.assertEqual(opt.state[p]["exp_avg_sq"].item(), 2.5)

    def test_fp32_scalar_bias_correction(self):
        # Native CUDA AdamW with foreach=False. Dividing by an FP32 tensor
        # instead of the scalar gives 399360.03125 on the first step.
        expected = (0.8989999890327454, 0.7981009483337402,
                    0.6973028779029846, 0.5966055393218994)
        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            for options in (dict(foreach=False), dict(fused=False)):
                p = torch.nn.Parameter(torch.ones(1, device="cuda", dtype=torch.float32))
                opt = torch.optim.AdamW([p], lr=0.1, **options)
                for weight in expected:
                    p.grad = torch.full_like(p, 399360.)
                    opt.step()
                    self.assertEqual(p.item(), weight)
        self.assertEqual(self.calls, [])

    def test_provider_iterator_is_not_consumed_before_writeback(self):
        from jittor._runtime.dispatch import override_kernel
        with jt.flag_scope(use_cuda=1):
            reference = _train(fused=False)
            consumed = []

            def iterator_updates(*args):
                consumed.append(1)
                yield from self.module._cuda_fused_adamw_updates(*args)

            with override_kernel("optim.adamw_fused", "cuda", iterator_updates,
                                 supports=self.module._supports):
                actual = _train()
        self.assertEqual(len(consumed), 4)
        for want, got in zip(reference, actual):
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-7)
    def test_fused_write_keeps_aliases_versions_and_pending_snapshots(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.], device='cuda'))
        alias = p.detach()
        optimizer = torch.optim.AdamW([p], lr=.1)
        state_alias = None
        for _ in range(3):
            before = p.detach().cpu().numpy().copy()
            snapshot = p.detach().clone()
            version = p._autograd_version()
            pointer = p.data_ptr()
            p.grad = torch.ones_like(p)
            optimizer.step()
            assert p.data_ptr() == pointer == alias.data_ptr()
            assert p._autograd_version() > version
            assert alias._autograd_version() == p._autograd_version()
            assert p.is_leaf and p.requires_grad
            np.testing.assert_array_equal(snapshot.cpu().numpy(), before)
            np.testing.assert_array_equal(alias.cpu().numpy(), p.detach().cpu().numpy())
            moment = optimizer.state[p]['exp_avg']
            if state_alias is None:
                state_alias = moment.detach()
            assert state_alias.data_ptr() == moment.data_ptr()
            np.testing.assert_array_equal(state_alias.cpu().numpy(), moment.cpu().numpy())

    def test_batched_and_individual_writeback_match_every_optimizer_state(self):
        def run(batched):
            p = torch.nn.Parameter(torch.tensor([1., 2.], device='cuda'))
            q = torch.nn.Parameter(torch.tensor([3., 4.], device='cuda'))
            opt = torch.optim.AdamW([p, q], lr=.01)
            from jittor.compat.torch import optimizer_adam
            original = optimizer_adam._optimizer_update_many
            decisions = []

            def writer(targets, values):
                result = original(targets, values) if batched else False
                decisions.append(result)
                return result

            with patch.object(optimizer_adam, '_optimizer_update_many', writer):
                for step in range(4):
                    p.grad = torch.full_like(p, step + 1.)
                    q.grad = None if step == 1 else torch.full_like(q, .5)
                    opt.step()
            assert decisions == [batched] * 4
            return [t.detach().cpu().numpy().copy() for param in (p, q)
                    for t in (param, opt.state[param]['exp_avg'], opt.state[param]['exp_avg_sq'],
                              opt.state[param]['step'])]

        for actual, expected in zip(run(True), run(False)):
            np.testing.assert_array_equal(actual, expected)

    def test_fused_batch_respects_a_custom_tensor_writer(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.], device='cuda'))
        optimizer = torch.optim.AdamW([p], lr=.01)
        p.grad = torch.ones_like(p)
        calls = []
        original = type(p)._optimizer_update

        def writer(target, value):
            calls.append(target)
            return original(target, value)

        with patch.object(type(p), '_optimizer_update', writer):
            optimizer.step()
        assert any(target is p for target in calls)

    def test_zero_decay_adam_preserves_dynamic_onecycle_and_live_state(self):
        def run(**options):
            p = torch.nn.Parameter(torch.tensor([1., -2., .3], device='cuda'))
            frozen = torch.nn.Parameter(torch.ones((3,), device='cuda'), requires_grad=False)
            optimizer = torch.optim.Adam([frozen, p], lr=.01, **options)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.03, total_steps=12)
            observations = []
            for index in range(12):
                p.grad = torch.tensor([index/10 + .1, -.2, .5], device='cuda')
                optimizer.step()
                state = optimizer.state[p]
                assert state['step'].device.type == 'cpu'
                observations.extend(value.detach().cpu().numpy().copy()
                                    for value in (p, state['exp_avg'], state['exp_avg_sq'], state['step']))
                scheduler.step()
            np.testing.assert_array_equal(frozen.detach().cpu().numpy(), np.ones(3))
            return observations

        reference = run(fused=False)
        assert not self.calls
        for actual, expected in zip(run(), reference):
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
        assert len(self.calls) == 12
        self.calls.clear()
        run(foreach=False)
        assert not self.calls

    def test_adam_coupled_decay_stays_on_the_coupled_update(self):
        p = torch.nn.Parameter(torch.tensor([1., 2.], device='cuda'))
        optimizer = torch.optim.Adam([p], lr=.1, weight_decay=.2)
        p.grad = torch.zeros_like(p)
        optimizer.step()
        assert not self.calls
        np.testing.assert_allclose(p.detach().cpu().numpy(), [.9, 1.9], rtol=1e-6, atol=1e-7)


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestCudaEagerFusedAdamw(unittest.TestCase):
    """Exercises the real un-overridden C++ multi-tensor CUDA eager AdamW path."""

    def test_foreach_first_moment_matches_cuda_lerp(self):
        # Native CUDA FP32 AdamW after four steps, on both sides of weight=0.5.
        cases = (
            (None, .9, [137339.90625, -137339.90625, -.67867005, -.0015000063]),
            (True, .23, [398242.4375, -398242.4375, -5.394422, .09188795]),
        )
        with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
            for foreach, beta, expected in cases:
                for ready in (True, False):
                    with self.subTest(beta=beta, ready=ready):
                        p = torch.nn.Parameter(torch.ones(4, device="cuda"))
                        opt = torch.optim.AdamW([p], betas=(beta, .999), foreach=foreach)
                        for x, y in ((.7, 5.), (-.4, -5.), (.03, .1), (-7., .3)):
                            g = torch.tensor([399360., -399360., x, y], device="cuda")
                            p.grad = g if ready else g * 1.
                            if ready:
                                jt.sync_all(True)
                            opt.step()
                        m = opt.state[p]["exp_avg"]
                        self.assertEqual(m.device.type, "cuda")
                        np.testing.assert_array_equal(m.cpu().numpy(), np.array(expected, np.float32))

    def test_foreach_second_moment_matches_cuda_addcmul(self):
        # Native FP32 CUDA mul_ then addcmul_. The second step distinguishes
        # a fused accumulation from rounding the scaled square separately.
        steps = (
            ([5., .7, 7., -1.1], [.025, .00049, .049000002, .0012100001]),
            ([.3, -15., 7., -5.], [.025065, .22548953, .097951, .026208792]),
        )
        with jt.runtime.scope(use_cuda=1, backend_fallback="error"):
            for foreach, ready in ((None, True), (True, False)):
                with self.subTest(foreach=foreach, ready=ready):
                    p = torch.nn.Parameter(torch.ones(4, device="cuda"))
                    opt = torch.optim.AdamW([p], foreach=foreach)
                    for grad, expected in steps:
                        g = torch.tensor(grad, device="cuda")
                        p.grad = g if ready else g * 1.
                        if ready:
                            jt.sync_all(True)
                        opt.step()
                        v = opt.state[p]["exp_avg_sq"]
                        self.assertEqual(v.device.type, "cuda")
                        np.testing.assert_array_equal(v.cpu().numpy(), np.array(expected, np.float32))

    def test_eager_adamw_matches_per_param_across_dtypes_and_mixed_steps(self):
        rng = np.random.RandomState(123)
        from jittor._runtime.dispatch import override_kernel
        from jittor.backends.cuda.kernels.optim import fused_adamw_cuda
        with jt.flag_scope(use_cuda=1):
            for dtype, eps, rtol, atol in (
                (torch.float32, 1e-8, 1e-5, 1e-7),
                (torch.float16, 1e-4, 2e-3, 2e-3),
                (torch.bfloat16, 1e-4, 2e-2, 2e-2),
            ):
                shapes = [(17,), (64, 33), (128, 128)]
                inits = [rng.randn(*s).astype(np.float32) for s in shapes]
                grads_seq = [
                    [rng.randn(*s).astype(np.float32) * 0.1 for s in shapes]
                    for _ in range(5)
                ]

                def run(fused, eps_val):
                    params = [torch.nn.Parameter(torch.tensor(a, device="cuda", dtype=dtype))
                              for a in inits]
                    opt = torch.optim.AdamW(params, lr=1e-2, eps=eps_val, weight_decay=0.05, fused=fused)
                    for step_idx, gs in enumerate(grads_seq):
                        live_grads = []
                        for j, (p, g) in enumerate(zip(params, gs)):
                            # Skip param 1 on step 1 to exercise mixed step counts.
                            if step_idx == 1 and j == 1:
                                p.grad = None
                            else:
                                p.grad = torch.tensor(g, device="cuda", dtype=dtype)
                                live_grads.append(p.grad)
                        if live_grads:
                            jt.sync(live_grads)
                        opt.step()
                    return [p.detach().float().cpu().numpy() for p in params]

                ref = run(fused=False, eps_val=eps)
                got = run(fused=None, eps_val=eps)
                for want, actual in zip(ref, got):
                    np.testing.assert_allclose(actual, want, rtol=rtol, atol=atol)

                # Also verify parity vs FusedAdamwOp at default eps=1e-8 (bit-exact
                # for fp32; 1-2 ULP rounding tolerance for fp16/bf16).
                orig_fn = fused_adamw_cuda._cuda_fused_adamw_updates

                def wrapped(*args):
                    return orig_fn(*args)

                with override_kernel("optim.adamw_fused", "cuda", wrapped,
                                     supports=fused_adamw_cuda._supports):
                    ref_fused_op = run(fused=None, eps_val=1e-8)
                got_eager_op = run(fused=None, eps_val=1e-8)
                fused_rtol = 1e-6 if dtype == torch.float32 else rtol
                fused_atol = 1e-7 if dtype == torch.float32 else atol
                for want, actual in zip(ref_fused_op, got_eager_op):
                    np.testing.assert_allclose(actual, want, rtol=fused_rtol, atol=fused_atol)

    def test_eager_adamw_respects_writer_patches_and_saved_readers(self):
        from jittor._runtime.dispatch import override_kernel
        from jittor.backends.cuda.kernels.optim import fused_adamw_cuda
        from jittor.compat.torch import optimizer_adam
        with jt.flag_scope(use_cuda=1):
            # 0) Verify steady-state steps actually hit the C++ eager path
            #    (only step 0 falls back while m/v are pending zeros).
            p = torch.nn.Parameter(torch.tensor([1., 2., 3., 4.], device="cuda"))
            opt = torch.optim.AdamW([p], lr=0.01)
            fallback_hits = []
            orig_fused = fused_adamw_cuda._cuda_fused_adamw_updates

            def spy_fused(*args):
                fallback_hits.append(1)
                return orig_fused(*args)

            spy_fused._is_builtin_cuda_fused_adamw = True
            with override_kernel("optim.adamw_fused", "cuda", spy_fused,
                                 supports=fused_adamw_cuda._supports):
                for _ in range(3):
                    p.grad = torch.tensor([1., 1., 1., 1.], device="cuda")
                    jt.sync([p.grad])
                    opt.step()
            self.assertEqual(fallback_hits, [1])

            # 1) Patching _optimizer_update_many disables the C++ eager bypass.
            hits = []
            orig_many = optimizer_adam._optimizer_update_many

            def tracked_many(targets, values):
                hits.append(len(targets))
                return orig_many(targets, values)

            with patch.object(optimizer_adam, "_optimizer_update_many", tracked_many):
                p.grad = torch.full_like(p, 2.0)
                opt.step()
            self.assertEqual(hits, [3])

            # 2) Patching type(p)._optimizer_update disables the C++ eager bypass.
            calls = []
            orig_one = type(p)._optimizer_update

            def tracked_one(target, value):
                calls.append(target)
                return orig_one(target, value)

            with patch.object(type(p), "_optimizer_update", tracked_one):
                p.grad = torch.full_like(p, 3.0)
                opt.step()
            self.assertTrue(any(t is p for t in calls))

            # 3) Pending snapshot + storage alias must stay intact after step 0.
            alias = p.detach()
            before = p.detach().cpu().numpy().copy()
            snap = p.detach().clone()
            ptr = p.data_ptr()
            ver = p._autograd_version()
            p.grad = torch.ones_like(p)
            opt.step()
            self.assertEqual(p.data_ptr(), ptr)
            self.assertEqual(alias.data_ptr(), ptr)
            self.assertGreater(p._autograd_version(), ver)
            np.testing.assert_array_equal(snap.cpu().numpy(), before)
            np.testing.assert_array_equal(alias.cpu().numpy(), p.detach().cpu().numpy())

    def test_fast_module_parameters_traversal_parity(self):
        class Block(torch.nn.Module):
            def __init__(self, tied):
                super().__init__()
                self.lin = torch.nn.Linear(8, 8)
                self.tied = tied
                self.register_buffer("buf", torch.zeros(8))
                self.plain_tensor = torch.ones(4)

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = torch.nn.Parameter(torch.randn(8))
                self.blocks = torch.nn.ModuleList([Block(self.shared) for _ in range(3)])

        net = Net()
        params_dedup = list(net.parameters())
        params_named = [p for _, p in net.named_parameters()]
        self.assertEqual([id(p) for p in params_dedup], [id(p) for p in params_named])
        self.assertEqual(len(params_dedup), 1 + 3 * 2)  # shared + 3*(weight,bias), no buffers/plain tensors

        # Non-recursive only returns direct parameters on net.
        direct = list(net.parameters(recurse=False))
        self.assertEqual([id(p) for p in direct], [id(net.shared)])


if __name__ == "__main__":
    unittest.main()
