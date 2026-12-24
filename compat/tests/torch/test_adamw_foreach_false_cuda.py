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

if __name__ == "__main__":
    unittest.main()
