"""Targeted CUDA regressions for AdamW(foreach=False) and clip_grad public APIs."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

import jittor as jt
from _helpers import capability as _test_capability


def _run_adamw(dtype, *, foreach=None, fused=None, weight_decay=0.01, steps=4):
    torch.manual_seed(7)
    model = torch.nn.Sequential(
        torch.nn.Linear(32, 64),
        torch.nn.GELU(),
        torch.nn.Linear(64, 16),
    ).to(device="cuda", dtype=dtype)
    opt = torch.optim.AdamW(
        model.parameters(), lr=1e-2, weight_decay=weight_decay,
        foreach=foreach, fused=fused,
    )
    rng = np.random.RandomState(3)
    for _ in range(steps):
        x = torch.tensor(rng.randn(8, 32).astype("float32"), device="cuda", dtype=dtype)
        loss = model(x).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    jt.sync_all(True)
    return [p.detach().float().cpu().numpy().copy() for p in model.parameters()]


@unittest.skipIf(not _test_capability.check_accelerator("cuda", backend=jt).enabled,
                 "no usable CUDA in this build")
class TestAdamwForeachFalseCuda(unittest.TestCase):
    def test_foreach_false_matches_unfused_without_invoking_fused_hook(self):
        from jittor.backends.cuda.kernels.optim import fused_adamw_cuda
        from jittor._runtime.dispatch import override_kernel

        hook_calls = []
        original = fused_adamw_cuda._cuda_fused_adamw_updates

        def counted(*args):
            hook_calls.append(1)
            return original(*args)

        with jt.flag_scope(use_cuda=1), override_kernel(
            "optim.adamw_fused", "cuda", counted, supports=fused_adamw_cuda._supports
        ):
            fb0 = jt.core.backend_fallback_count()
            ref_fp32 = _run_adamw(torch.float32, foreach=False, fused=False)
            got_fp32 = _run_adamw(torch.float32, foreach=False, fused=None)
            self.assertEqual(hook_calls, [])
            for want, got in zip(ref_fp32, got_fp32):
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)

            ref_bf16 = _run_adamw(torch.bfloat16, foreach=False, fused=False)
            got_bf16 = _run_adamw(torch.bfloat16, foreach=False, fused=None)
            self.assertEqual(hook_calls, [])
            for want, got in zip(ref_bf16, got_bf16):
                np.testing.assert_allclose(got, want, rtol=1e-2, atol=1e-2)
            self.assertEqual(jt.core.backend_fallback_count(), fb0)

    def test_foreach_false_preserves_storage_and_handles_view_partition(self):
        with jt.flag_scope(use_cuda=1):
            base = torch.randn(256, device="cuda", dtype=torch.float32)
            part = base.narrow(0, 0, 256).detach().requires_grad_(True)
            ptr_before = part.data_ptr()
            opt = torch.optim.AdamW([part], lr=1e-2, weight_decay=0.05, foreach=False)
            # Materialize step state tensor as DeepSpeed ZeRO does.
            for _ in range(3):
                part.grad = torch.ones_like(part) * 0.25
                opt.step()
                _ = opt.state[part]["step"]
            jt.sync_all(True)
            self.assertEqual(part.data_ptr(), ptr_before)
            self.assertEqual(int(opt.state[part]["step"].item()), 3)

    def test_public_get_total_norm_and_clip_grads_with_norm_published(self):
        self.assertTrue(callable(getattr(torch.nn.utils, "get_total_norm", None)))
        self.assertTrue(callable(getattr(torch.nn.utils, "clip_grads_with_norm_", None)))
        self.assertIs(torch.nn.utils.get_total_norm, torch.nn.utils.clip_grad.get_total_norm)
        self.assertIs(
            torch.nn.utils.clip_grads_with_norm_,
            torch.nn.utils.clip_grad.clip_grads_with_norm_,
        )
        with jt.flag_scope(use_cuda=1):
            g1 = torch.tensor([3.0, 4.0], device="cuda", dtype=torch.float32)
            g2 = torch.tensor([12.0], device="cuda", dtype=torch.float32)
            l2 = torch.nn.utils.get_total_norm([g1, g2], norm_type=2.0)
            inf_n = torch.nn.utils.get_total_norm([g1, g2], norm_type=float("inf"))
            self.assertAlmostEqual(float(l2.item()), 13.0, places=5)
            self.assertAlmostEqual(float(inf_n.item()), 12.0, places=5)
            # Non-finite Inf-norm propagation.
            bad = torch.tensor([1.0, float("nan")], device="cuda", dtype=torch.bfloat16)
            z32 = torch.zeros((1,), device="cuda", dtype=torch.float32)
            self.assertFalse(bool(torch.isfinite(
                torch.nn.utils.get_total_norm([bad, z32], norm_type=float("inf"))
            ).item()))
            # Clip via lightweight grad holder with active optimizer present.
            p = torch.nn.Parameter(torch.ones(4, device="cuda"))
            _ = torch.optim.AdamW([p], lr=1e-3)
            holder = SimpleNamespace(grad=g1.clone())
            torch.nn.utils.clip_grads_with_norm_(
                [holder], 1.0, torch.tensor(5.0, device="cuda", dtype=torch.float32)
            )
            np.testing.assert_allclose(
                holder.grad.cpu().numpy(),
                np.array([3.0, 4.0], dtype=np.float32) / (5.0 + 1e-6),
                rtol=1e-5, atol=1e-6,
            )



    def test_tracked_param_slots_o1_miss_and_inplace_rebind(self):
        from jittor.compat.torch.installers.tensor.autograd_api import _param_slots

        with jt.flag_scope(use_cuda=1):
            p1 = torch.nn.Parameter(torch.ones(4, device="cuda"))
            p2 = torch.nn.Parameter(torch.ones(4, device="cuda"))
            other = torch.nn.Parameter(torch.ones(4, device="cuda"))
            opt = torch.optim.AdamW([p1, p2], lr=1e-3, foreach=False)
            self.assertEqual(len(_param_slots(opt, p1)), 1)
            old_index = opt.__dict__["_torch_param_slots"]
            # Miss on non-member parameter must reuse cached index without rebuilding.
            self.assertEqual(_param_slots(opt, other), ())
            self.assertIs(opt.__dict__["_torch_param_slots"], old_index)
            # In-place parameter replacement (3DGS style) must invalidate and rescan.
            opt.param_groups[0]["params"][0] = other
            slots = _param_slots(opt, other)
            self.assertEqual(len(slots), 1)
            self.assertIsNot(opt.__dict__["_torch_param_slots"], old_index)
            # Replacing group["params"] must immediately release the old param list (no FSDP leak).
            import weakref
            ephemeral = torch.nn.Parameter(torch.ones(4, device="cuda"))
            opt2 = torch.optim.AdamW([ephemeral, p2], lr=1e-3, foreach=False)
            ephemeral.grad = torch.ones_like(ephemeral)
            ref_list = weakref.ref(opt2.param_groups[0]["params"])
            opt2.param_groups[0]["params"] = [p2, other]
            del ephemeral
            self.assertIsNone(ref_list())
            # Zero-sized CPU param under use_cuda=1 must not enter CUDA eager AdamW.
            zcpu = torch.nn.Parameter(torch.empty(0, device="cpu", dtype=torch.float32))
            zref = torch.nn.Parameter(torch.empty(0, device="cpu", dtype=torch.float32))
            zopt = torch.optim.AdamW([zcpu], lr=1e-3, foreach=False)
            zopt_ref = torch.optim.AdamW([zref], lr=1e-3, foreach=False, fused=False)
            zcpu.grad = torch.empty(0, device="cpu", dtype=torch.float32)
            zref.grad = torch.empty(0, device="cpu", dtype=torch.float32)
            with jt.no_grad():
                self.assertFalse(jt.core._try_cuda_eager_fused_adamw(
                    [(zcpu, zopt.param_groups[0]["m"][0], zopt.param_groups[0]["values"][0], zcpu.grad, 0)],
                    1e-3, 0.9, 0.999, 0.01, 1e-8,
                ))
            zopt.step()
            zopt_ref.step()
            self.assertEqual(
                int(zopt.param_groups[0]["param_steps"][0]),
                int(zopt_ref.param_groups[0]["param_steps"][0]),
            )
            # _TrackedParamList must hit C++ _optim_params_plain / _optim_state_buffers_aligned
            # fast paths, while custom list subclasses overriding __getitem__/__len__/__iter__ must decline.
            pl = opt.param_groups[0]["params"]
            other.grad = torch.ones_like(other)
            p2.grad = torch.ones_like(p2)
            opt.step()
            jt.sync_all(True)
            self.assertTrue(jt.core._optim_state_buffers_aligned(pl, [opt.param_groups[0]["m"]], jt.Var))
            p_plain = jt.ones((4,))
            p_plain.sync()
            opt_plain = torch.optim.AdamW([p_plain], lr=1e-3, foreach=False)
            self.assertTrue(jt.core._optim_params_plain(opt_plain.param_groups[0]["params"], jt.Var, False))

            class _CustomGetitemList(list):
                def __getitem__(self, idx):
                    return super().__getitem__(idx)

            bad = _CustomGetitemList(pl)
            self.assertFalse(jt.core._optim_state_buffers_aligned(bad, [opt.param_groups[0]["m"]], jt.Var))
            self.assertFalse(jt.core._optim_params_plain(_CustomGetitemList([p_plain]), jt.Var, False))



    def test_tracked_param_list_reorder_exception_and_serialization(self):
        import copy
        import pickle
        from jittor.compat.torch.installers.tensor.autograd_api import _param_slots
        from jittor.compat.torch.optim_frontend import _TrackedParamList

        with jt.flag_scope(use_cuda=1):
            u = torch.nn.Parameter(torch.tensor([1.0], device="cuda"))
            v = torch.nn.Parameter(torch.tensor([2.0], device="cuda"))
            opt = torch.optim.SGD([u, v], lr=0.1)
            u.grad = torch.ones_like(u)
            v.grad = torch.ones_like(v)
            opt.param_groups[0]["params"].reverse()
            u.grad = None
            v.grad = torch.ones_like(v) * 3.0
            opt.step()
            self.assertAlmostEqual(float(u.item()), 1.0, places=5)
            self.assertAlmostEqual(float(v.item()), 1.7, places=5)

            opt.param_groups[0]["params"].sort(key=lambda t: id(t))
            self.assertEqual(len(_param_slots(opt, u)), 1)
            self.assertEqual(len(_param_slots(opt, v)), 1)

            w = torch.nn.Parameter(torch.tensor([5.0], device="cuda"))
            def bad_gen():
                yield w
                raise ValueError("partial extend failure")
            with self.assertRaises(ValueError):
                opt.param_groups[0]["params"].extend(bad_gen())
            self.assertEqual(len(_param_slots(opt, w)), 1)

        pl = _TrackedParamList([10, 20, 30])
        pl.append(40)
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            pl2 = pickle.loads(pickle.dumps(pl, protocol=proto))
            self.assertIsInstance(pl2, _TrackedParamList)
            self.assertEqual(list(pl2), [10, 20, 30, 40])
            pl2.reverse()
            self.assertEqual(list(pl2), [40, 30, 20, 10])
        pl3 = copy.deepcopy(pl)
        self.assertIsInstance(pl3, _TrackedParamList)
        self.assertEqual(list(pl3), [10, 20, 30, 40])

    def test_cuda_step_counter_aliased_to_grad_or_param_matches_pytorch_order(self):
        """CUDA step counter aliasing grad (eager + graph fallback + strided view + raw Var)
        must increment step BEFORE reading grad, matching PyTorch 2.11."""
        from jittor.backends.cuda.kernels.optim import fused_adamw_cuda

        def _run_case(*, disable_eager=False, raw_var=False, strided_grad=False):
            p = torch.nn.Parameter(torch.ones((1,), device="cuda", dtype=torch.float32))
            opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.01, foreach=False)
            p.grad = torch.ones_like(p)
            opt.step()
            jt.sync_all(True)

            if strided_grad:
                buf = torch.tensor([1.0, 99.0], device="cuda", dtype=torch.float32)
                cnt = buf[0]
                g_alias = buf[::2]  # non-contiguous view overlapping cnt
            else:
                cnt = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                g_alias = cnt.view_as(p)

            if raw_var:
                list.__setitem__(opt.param_groups[0]["_torch_steps"], 0, cnt)
            else:
                opt.state[p]["step"] = cnt
            p.grad = g_alias

            orig_eager = fused_adamw_cuda._EAGER_CUDA_ADAMW
            try:
                if disable_eager:
                    fused_adamw_cuda._EAGER_CUDA_ADAMW = None
                opt.step()
                jt.sync_all(True)
            finally:
                fused_adamw_cuda._EAGER_CUDA_ADAMW = orig_eager

            return float(opt.state[p]["exp_avg"].item()), float(p.item()), float(cnt.item())

        with jt.flag_scope(use_cuda=1):
            # Reference: fused=False sequential PyTorch semantics (step 1->2 first, then g=2.0).
            p_ref = torch.nn.Parameter(torch.ones((1,), device="cuda", dtype=torch.float32))
            opt_ref = torch.optim.AdamW([p_ref], lr=0.1, weight_decay=0.01, foreach=False, fused=False)
            p_ref.grad = torch.ones_like(p_ref)
            opt_ref.step()
            jt.sync_all(True)
            cnt_ref = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            opt_ref.state[p_ref]["step"] = cnt_ref
            p_ref.grad = cnt_ref.view_as(p_ref)
            opt_ref.step()
            jt.sync_all(True)
            ref_m = float(opt_ref.state[p_ref]["exp_avg"].item())
            ref_p = float(p_ref.item())
            self.assertAlmostEqual(ref_m, 0.29, places=5)
            self.assertAlmostEqual(ref_p, 0.801583, places=5)

            for kwargs in (
                {"disable_eager": False, "raw_var": False, "strided_grad": False},
                {"disable_eager": True, "raw_var": False, "strided_grad": False},
                {"disable_eager": False, "raw_var": False, "strided_grad": True},
                {"disable_eager": True, "raw_var": False, "strided_grad": True},
            ):
                got_m, got_p, got_cnt = _run_case(**kwargs)
                self.assertAlmostEqual(got_m, ref_m, places=5, msg=str(kwargs))
                self.assertAlmostEqual(got_p, ref_p, places=5, msg=str(kwargs))
                self.assertAlmostEqual(got_cnt, 2.0, places=5, msg=str(kwargs))

            # Raw jt.Var directly stored in param_steps must also be detected by
            # _has_shared_step_counters and _has_aliased_adamw_tensors.
            c_raw = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            p_raw = torch.nn.Parameter(torch.ones((1,), device="cuda", dtype=torch.float32))
            m_raw = torch.zeros_like(p_raw)
            v_raw = torch.zeros_like(p_raw)
            g_raw = c_raw.view_as(p_raw)
            jt.sync_all(True)
            self.assertTrue(fused_adamw_cuda._has_shared_step_counters([c_raw, c_raw.view(())], [0, 1]))
            self.assertTrue(fused_adamw_cuda._has_aliased_adamw_tensors(
                [(p_raw, m_raw, v_raw, g_raw, 1)], [c_raw], [0],
            ))
            # Distinct non-overlapping CUDA counter still passes alias check.
            c_other = torch.tensor(1.0, device="cuda", dtype=torch.float32)
            g_other = torch.ones_like(p_raw)
            jt.sync_all(True)
            self.assertFalse(fused_adamw_cuda._has_aliased_adamw_tensors(
                [(p_raw, m_raw, v_raw, g_other, 1)], [c_other], [0],
            ))


    def test_cross_parameter_grad_reads_post_update_storage(self):
        from unittest.mock import patch
        from jittor.backends.cuda.kernels.optim import fused_adamw_cuda as fused

        with jt.flag_scope(use_cuda=1):
            for eager in (fused._EAGER_CUDA_ADAMW, None):
                for stride in (1, 2):
                    for pending in (False, True):
                        with self.subTest(eager=bool(eager), stride=stride, pending=pending), patch.object(
                                fused, "_EAGER_CUDA_ADAMW", eager):
                            p = torch.nn.Parameter(torch.full((4,), 0.01, device="cuda"))
                            q = torch.nn.Parameter(torch.ones(2, device="cuda"))
                            opt = torch.optim.AdamW([p, q], lr=0.1, weight_decay=0.1, foreach=False)
                            p.grad = torch.ones_like(p)
                            q.grad = p.detach()[:2 * stride:stride]
                            if not pending:
                                jt.sync_all(True)
                            opt.step()
                            # The first update flips the sign from +0.01 to -0.0901.
                            np.testing.assert_allclose(q.tolist(), [1.09] * 2, atol=1e-6)
                            np.testing.assert_allclose(
                                opt.state[q]["exp_avg"].tolist(), [-0.00901] * 2, atol=1e-6)

    def test_retained_counter_storage_and_fractional_steps(self):
        from unittest.mock import patch
        from jittor.backends.cuda.kernels.optim import fused_adamw_cuda as fused

        with jt.flag_scope(use_cuda=1):
            for eager in (fused._EAGER_CUDA_ADAMW, None):
                for kind in ("native", "raw", "cpu", "cuda", "fraction", "negative"):
                    with self.subTest(eager=bool(eager), kind=kind), patch.object(
                            fused, "_EAGER_CUDA_ADAMW", eager):
                        p = torch.nn.Parameter(torch.tensor(2.0, device="cuda"))
                        opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.1, foreach=False)
                        p.grad = torch.ones_like(p)
                        opt.step()
                        start = {"fraction": 0.5, "negative": -0.5}.get(kind, 1.0)
                        if kind == "cpu":
                            counter = opt.state[p]["step"]
                        elif kind == "native":
                            counter = jt.array(start).stop_grad()
                        else:
                            counter = torch.tensor(start, device="cuda")
                        if kind in ("native", "raw"):
                            list.__setitem__(opt.param_groups[0]["_torch_steps"], 0, counter)
                        else:
                            opt.state[p]["step"] = counter
                        jt.sync_all(True)
                        ptr = counter._storage_address
                        opt.step()
                        jt.sync_all(True)
                        self.assertEqual(counter._storage_address, ptr)
                        self.assertIs(opt.state[p]["step"], counter)
                        step = start + 1
                        self.assertEqual(counter.copy().item(), step)
                        denom = (0.001999 / (1 - 0.999 ** step)) ** 0.5 + 1e-8
                        expected = 1.88 * 0.99 - 0.019 / ((1 - 0.9 ** step) * denom)
                        self.assertAlmostEqual(p.item(), expected, places=5)

    def test_scalar_state_write_order(self):
        # PyTorch 2.11 CUDA values after two steps with unit gradients.
        cases = {
            "parameter": (2.7637913, 0.19, 0.001999),
            "exp_avg": (1.119346, 1.09, 0.001999),
            "exp_avg_sq": (1.8551973, 0.19, 1.0009991),
            "decay_before_grad": (1.76394, 0.27612, 0.0044631),
        }
        with jt.flag_scope(use_cuda=1):
            for kind, expected in cases.items():
                with self.subTest(kind=kind):
                    p = torch.nn.Parameter(torch.tensor(2.0, device="cuda"))
                    opt = torch.optim.AdamW([p], lr=0.1, weight_decay=0.1, foreach=False)
                    p.grad = torch.ones_like(p)
                    opt.step()
                    state = opt.state[p]
                    if kind == "decay_before_grad":
                        p.grad = p.detach()
                    else:
                        state["step"] = p.detach() if kind == "parameter" else state[kind]
                    opt.step()
                    np.testing.assert_allclose(
                        (p.item(), state["exp_avg"].item(), state["exp_avg_sq"].item()),
                        expected, rtol=1e-5, atol=1e-6)

    def test_mixed_moment_dtype_and_native_step_overflow(self):
        with jt.flag_scope(use_cuda=1):
            p = torch.nn.Parameter(torch.ones(2, device="cuda"))
            opt = torch.optim.AdamW([p], foreach=False)
            p.grad = torch.ones_like(p)
            opt.step()
            state = opt.state[p]
            with jt.no_grad():
                self.assertFalse(jt.core._try_cuda_eager_fused_adamw(
                    [(p, state["exp_avg"], state["exp_avg_sq"], p.grad, 2 ** 63 - 1)],
                    0.1, 0.9, 0.999, 0.01, 1e-8))
            state["exp_avg"] = torch.zeros_like(p, dtype=torch.float64)
            with self.assertRaises(RuntimeError):
                opt.step()


if __name__ == "__main__":
    unittest.main()
