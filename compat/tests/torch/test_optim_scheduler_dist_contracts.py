"""Regression tests for #19146, #19139, #19138, #19175, and #19165."""
import unittest
import warnings
from unittest.mock import patch

import jittor as jt
import numpy as np
import torch

from _helpers import capability as _test_capability

_DEVICES = ["cpu"] + (["cuda"] if _test_capability.check_accelerator("cuda", backend=jt).enabled else [])


class TestOptimSchedulerDistContracts(unittest.TestCase):
    def test_adan_cpu_cuda_relocation_and_mixed_groups(self):
        # Regression for #19146
        for dev in _DEVICES:
            with self.subTest(device=dev):
                p1 = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                opt1 = torch.optim.Adan([p1], lr=0.01)
                opt1.step((p1 * p1).sum())
                self.assertEqual(opt1.n_step, 1)
                self.assertEqual(p1.device.type, dev)
                np.testing.assert_allclose(p1.detach().cpu().numpy(), [0.99, 1.99], rtol=1e-4, atol=1e-4)

                p2 = torch.tensor([1.0, 2.0], device=dev, requires_grad=True)
                opt2 = torch.optim.Adan([p2], lr=0.01)
                opt2.backward((p2 * p2).sum())
                opt2.step()
                self.assertEqual(opt2.n_step, 1)
                np.testing.assert_allclose(p2.detach().cpu().numpy(), p1.detach().cpu().numpy(), rtol=1e-6, atol=1e-6)

        if "cuda" in _DEVICES:
            # Mixed-device parameter groups (CPU + CUDA) in one Adan optimizer
            p_cpu = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="cpu"))
            p_cuda = torch.nn.Parameter(torch.tensor([1.0, 2.0], device="cuda"))
            opt_mix = torch.optim.Adan([{"params": [p_cpu]}, {"params": [p_cuda]}], lr=0.01)
            (p_cpu * p_cpu).sum().backward()
            (p_cuda * p_cuda).sum().backward()
            opt_mix.step()
            self.assertEqual(p_cpu.device.type, "cpu")
            self.assertEqual(p_cuda.device.type, "cuda")
            np.testing.assert_allclose(p_cpu.detach().numpy(), [0.99, 1.99], rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(p_cuda.detach().cpu().numpy(), [0.99, 1.99], rtol=1e-4, atol=1e-4)

            # Relocating parameter via Module.to("cuda") after Adan construction
            m = torch.nn.Linear(2, 1, bias=False)
            opt_reloc = torch.optim.Adan(m.parameters(), lr=0.01)
            m.to("cuda")
            (m.weight * m.weight).sum().backward()
            opt_reloc.step()
            self.assertEqual(m.weight.device.type, "cuda")

    def test_reduce_lr_on_plateau_pytorch_state_dict_and_edge_cases(self):
        # Regression for #19139
        expected_keys = [
            "_last_lr", "best", "cooldown", "cooldown_counter", "default_min_lr",
            "eps", "factor", "last_epoch", "min_lrs", "mode", "mode_worse",
            "num_bad_epochs", "patience", "threshold", "threshold_mode",
        ]
        p = torch.nn.Parameter(torch.ones(2))
        o = torch.optim.SGD([p], lr=0.1)
        with self.assertRaises(ValueError):
            torch.optim.lr_scheduler.ReduceLROnPlateau(o, factor=1.0)

        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(o, mode="min", factor=0.5, patience=1, cooldown=1)
        sd0 = sch.state_dict()
        self.assertEqual(sorted(sd0.keys()), expected_keys)
        self.assertEqual(sd0["default_min_lr"], 0.0)
        self.assertEqual(sd0["mode_worse"], float("inf"))
        self.assertEqual(sd0["best"], float("inf"))
        # Mutating returned state_dict lists must not mutate scheduler state
        sd0["min_lrs"].append(99.0)
        self.assertEqual(len(sch.min_lrs), 1)

        torch_state = {
            "_last_lr": [0.1], "best": 1.0, "cooldown": 1, "cooldown_counter": 0,
            "default_min_lr": 0.0, "eps": 1e-8, "factor": 0.5, "last_epoch": 2,
            "min_lrs": [0.0], "mode": "min", "mode_worse": float("inf"),
            "num_bad_epochs": 1, "patience": 1, "threshold": 1e-4,
            "threshold_mode": "rel",
        }
        sch.load_state_dict(torch_state)
        torch_state["min_lrs"].append(88.0)
        self.assertEqual(len(sch.min_lrs), 1)
        self.assertEqual(sorted(sch.state_dict().keys()), expected_keys)
        sch.step(1.0)
        self.assertAlmostEqual(float(o.param_groups[0]["lr"]), 0.05, places=6)
        self.assertEqual(sch.state_dict()["last_epoch"], 3)
        self.assertEqual(sch.state_dict()["cooldown_counter"], 1)

        # Cooldown suppresses bad-epoch increment; NaN metric does not overwrite best
        sch.step(float("nan"))
        self.assertEqual(sch.state_dict()["best"], 1.0)
        self.assertEqual(sch.state_dict()["cooldown_counter"], 0)
        self.assertEqual(sch.state_dict()["num_bad_epochs"], 0)

        # Explicit float epoch is preserved and emits deprecation warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            sch.step(1.0, epoch=2.5)
        self.assertEqual(sch.state_dict()["last_epoch"], 2.5)
        self.assertTrue(any("epoch" in str(w.message).lower() for w in caught))

        # Adding a param group with scalar min_lr updates & persists min_lrs
        o.add_param_group({"params": [torch.nn.Parameter(torch.ones(2))], "lr": 0.2})
        sch.step(1.0)
        self.assertEqual(len(sch.min_lrs), 2)
        self.assertAlmostEqual(float(o.param_groups[1]["lr"]), 0.1, places=6)

        # Adding a param group with explicit list min_lr raises RuntimeError on reduction
        p_a, p_b = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
        o3 = torch.optim.SGD([{"params": [p_a], "lr": 0.1}, {"params": [p_b], "lr": 0.1}])
        sch3 = torch.optim.lr_scheduler.ReduceLROnPlateau(o3, mode="min", factor=0.5, patience=0, min_lr=[1e-5, 2e-5])
        self.assertIsNone(sch3.state_dict()["default_min_lr"])
        sch3.step(1.0)
        o3.add_param_group({"params": [torch.nn.Parameter(torch.ones(2))], "lr": 0.1})
        with self.assertRaises(RuntimeError):
            sch3.step(1.0)

        # Backward compatibility with legacy Jittor checkpoint keys (num_bad, min_lr, best=None)
        o2 = torch.optim.SGD([torch.nn.Parameter(torch.ones(2))], lr=0.1)
        sch2 = torch.optim.lr_scheduler.ReduceLROnPlateau(o2, mode="min", factor=0.5, patience=1)
        sch2.load_state_dict({
            "_last_lr": [0.1], "best": None, "cooldown": 0, "cooldown_counter": 0,
            "eps": 1e-8, "factor": 0.5, "min_lr": 0.0, "min_lrs": [0.0],
            "mode": "min", "num_bad": 0, "patience": 1, "threshold": 1e-4,
            "threshold_mode": "rel",
        })
        self.assertEqual(sch2.state_dict()["best"], float("inf"))
        sch2.step(1.0)
        self.assertEqual(sch2.state_dict()["best"], 1.0)

    def test_adam_and_adamw_load_state_dict_step_isolated_and_fused_dtype(self):
        # Regression for #19138
        for dev in _DEVICES:
            for opt_cls in (torch.optim.Adam, torch.optim.AdamW):
                with self.subTest(device=dev, opt=opt_cls.__name__):
                    p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5], device=dev))
                    w = torch.tensor([3.0, -1.0, 2.0], device=dev)
                    opt1 = opt_cls([p], lr=0.01, betas=(0.9, 0.999), weight_decay=0.01)
                    for _ in range(2):
                        opt1.zero_grad()
                        (p * w).sum().backward()
                        opt1.step()
                    sd = opt1.state_dict()
                    mid = p.detach().clone()

                    opt2 = opt_cls([p], lr=0.01, betas=(0.9, 0.999), weight_decay=0.01)
                    opt2.load_state_dict(sd)
                    self.assertIsNot(opt2.state[p]["step"], opt1.state[p]["step"])

                    for _ in range(2):
                        opt1.zero_grad()
                        (p * w).sum().backward()
                        opt1.step()
                    p1 = p.detach().clone()
                    self.assertEqual(float(opt1.state[p]["step"]), 4.0)
                    self.assertEqual(float(opt2.state[p]["step"]), 2.0)

                    with torch.no_grad():
                        p.copy_(mid)
                    opt2.zero_grad()
                    for _ in range(2):
                        (p * w).sum().backward()
                        opt2.step()
                        p.grad = None
                    p2 = p.detach().clone()
                    np.testing.assert_allclose(p2.cpu().numpy(), p1.cpu().numpy(), rtol=1e-5, atol=1e-5)

                    # Ordinary Adam preserves float64 step dtype in owned storage
                    sd64 = opt1.state_dict()
                    pid = next(iter(sd64["state"]))
                    sd64["state"][pid]["step"] = torch.tensor(3.0, dtype=torch.float64)
                    opt64 = opt_cls([p], lr=0.01)
                    opt64.load_state_dict(sd64)
                    self.assertEqual(opt64.state[p]["step"].dtype, torch.float64)
                    self.assertIsNot(opt64.state[p]["step"], sd64["state"][pid]["step"])

                    # Fused Adam (CUDA) and _restore_adam_step(fused/capturable) convert step to float32 on param device
                    if dev == "cuda":
                        opt_fused = opt_cls([p], lr=0.01, fused=True)
                        sd_f = opt1.state_dict()
                        sd_f["param_groups"][0]["fused"] = True
                        sd_f["state"][pid]["step"] = torch.tensor(3, dtype=torch.int64)
                        opt_fused.load_state_dict(sd_f)
                        self.assertEqual(opt_fused.state[p]["step"].dtype, torch.float32)
                        self.assertEqual(opt_fused.state[p]["step"].device.type, "cuda")
                        self.assertIsNot(opt_fused.state[p]["step"], sd_f["state"][pid]["step"])
                    from jittor.compat.torch.optimizer_state import _restore_adam_step
                    for raw_step in (torch.tensor(3.0, dtype=torch.float64), jt.array(3, dtype="int64")):
                        restored_cap = _restore_adam_step(raw_step, p, {"capturable": True})
                        self.assertEqual(str(restored_cap.dtype).replace("torch.", ""), "float32")
                        self.assertIsNot(restored_cap, raw_step)

    def test_distributions_negbin_device_dtype_constraints_and_expand(self):
        # Regression for #19175
        d = torch.distributions
        for dev in _DEVICES:
            with self.subTest(device=dev):
                t = lambda *v: torch.tensor(v, device=dev, dtype=torch.float32)
                nb = d.NegativeBinomial(t(5.0), t(0.3))
                s1 = nb.sample((2,))
                s0 = nb.sample()
                lp = nb.log_prob(torch.tensor([2.0], device=dev))
                self.assertEqual(tuple(s1.shape), (2, 1))
                self.assertEqual(tuple(s0.shape), (1,))
                self.assertEqual(s1.device.type, dev)
                self.assertEqual(s0.device.type, dev)
                self.assertEqual(lp.device.type, dev)
                self.assertTrue(bool(torch.isfinite(lp).all().item()))

                # Mixed float64/float32 total_count aligns to probs dtype, and total_count=0 log_prob(0)=0
                nb_mix_dt = d.NegativeBinomial(
                    torch.tensor([5.0], device=dev, dtype=torch.float64),
                    probs=torch.tensor([0.3], device=dev, dtype=torch.float32),
                )
                self.assertEqual(nb_mix_dt.total_count.dtype, torch.float32)
                nb_zero = d.NegativeBinomial(t(0.0), t(0.3))
                self.assertAlmostEqual(float(nb_zero.log_prob(t(0.0)).item()), 0.0, places=6)

                invalid_cases = [
                    ("Categorical_neg", lambda: d.Categorical(probs=t(-0.1, 1.1))),
                    ("Categorical_zero", lambda: d.Categorical(probs=t(0.0, 0.0))),
                    ("Categorical_0d", lambda: d.Categorical(probs=t(1.0).squeeze())),
                    ("Categorical_nan_logits", lambda: d.Categorical(logits=t(0.0, float("nan")))),
                    ("Categorical_all_neginf", lambda: d.Categorical(logits=t(float("-inf"), float("-inf")))),
                    ("Categorical_posinf", lambda: d.Categorical(logits=t(float("inf"), 0.0))),
                    ("Dirichlet_zero", lambda: d.Dirichlet(t(0.0, 1.0))),
                    ("Dirichlet_neg", lambda: d.Dirichlet(t(-1.0, 1.0))),
                    ("Binomial_bad_prob", lambda: d.Binomial(5.0, t(1.5))),
                    ("Binomial_neg_tc", lambda: d.Binomial(-1.0, t(0.5))),
                    ("Binomial_nonint_tc", lambda: d.Binomial(1.5, t(0.5))),
                    ("Binomial_nan_logits", lambda: d.Binomial(5.0, logits=t(float("nan")))),
                    ("Geometric_gt1", lambda: d.Geometric(t(1.5))),
                    ("Geometric_zero", lambda: d.Geometric(t(0.0))),
                    ("StudentT_neg_df", lambda: d.StudentT(t(-1.0))),
                    ("StudentT_nan_loc", lambda: d.StudentT(t(3.0), loc=float("nan"))),
                    ("StudentT_neg_scale", lambda: d.StudentT(t(2.0), scale=t(-1.0))),
                    ("Fisher_zero_df1", lambda: d.FisherSnedecor(t(0.0), t(1.0))),
                    ("Fisher_neg_df2", lambda: d.FisherSnedecor(t(1.0), t(-1.0))),
                    ("Beta_neg", lambda: d.Beta(t(-1.0), t(2.0))),
                    ("Gamma_neg", lambda: d.Gamma(t(-1.0), t(2.0))),
                    ("Poisson_neg", lambda: d.Poisson(t(-1.0))),
                    ("Chi2_neg", lambda: d.Chi2(t(-1.0))),
                    ("NegBin_neg_tc", lambda: d.NegativeBinomial(t(-1.0), t(0.3))),
                    ("NegBin_prob1", lambda: d.NegativeBinomial(t(5.0), t(1.0))),
                    ("NegBin_nan_logits", lambda: d.NegativeBinomial(t(5.0), logits=t(float("nan")))),
                ]
                for label, fn in invalid_cases:
                    with self.assertRaises(ValueError, msg=f"{label} on {dev}"):
                        fn()

                # Valid boundary values, NumPy array probs, and validate_args=False + expand() preservation
                _ = d.Categorical(probs=t(1.0, 2.0))
                _ = d.Categorical(probs=np.array([0.3, 0.7], dtype=np.float32))
                _ = d.Categorical(logits=t(float("-inf"), 0.0))
                _ = d.Geometric(t(1.0))
                _ = d.Poisson(t(0.0))
                _ = d.NegativeBinomial(t(5.0), t(0.0))
                g_nv = d.Gamma(t(-1.0), t(2.0), validate_args=False)
                self.assertEqual(tuple(g_nv.expand((3,)).batch_shape), (3,))
                c_nv = d.Categorical(probs=t(-0.1, 1.1), validate_args=False)
                self.assertEqual(tuple(c_nv.expand((3,)).batch_shape), (3,))
                with self.assertRaises(ValueError):
                    d.Categorical(probs=t(0.5, 0.5), logits=t(0.0, 0.0), validate_args=False)
                _ = d.Dirichlet(t(0.0, 1.0), validate_args=False)
                _ = d.Binomial(5.0, t(1.5), validate_args=False)
                _ = d.Geometric(t(1.5), validate_args=False)
                _ = d.StudentT(t(-1.0), validate_args=False)
                _ = d.FisherSnedecor(t(0.0), t(1.0), validate_args=False)
                _ = d.Beta(t(-1.0), t(2.0), validate_args=False)
                _ = d.Poisson(t(-1.0), validate_args=False)
                _ = d.Chi2(t(-1.0), validate_args=False)

                # Distribution.set_default_validate_args(False) respected
                prev_def = d.Distribution._validate_args
                try:
                    d.Distribution.set_default_validate_args(False)
                    _ = d.Gamma(t(-1.0), t(2.0))
                finally:
                    d.Distribution.set_default_validate_args(prev_def)

    def test_torch_distributed_uint8_avg_nccl_gating_and_bool_singleton(self):
        # Mock tests for #19165 (real 2-rank RTX 4090 NCCL verified in test_nccl_direct_collectives.py)
        from jittor.compat.torch.installers import distributed as dist_mod

        class FakeNcclGroup:
            def _collective_backend(self):
                return "nccl"
            def _all_reduce(self, tensor, op):
                assert op == "sum"
                peer = torch.tensor([201, 202, 251, 254], dtype=torch.uint8, device=tensor.device)
                return ((tensor.int32() + peer.int32()) % 256).cast("uint8")

        class FakeGlooGroup:
            def __init__(self):
                self.ops = []
            def _collective_backend(self):
                return "gloo"
            def _all_reduce(self, tensor, op):
                self.ops.append(op)
                return tensor

        x = torch.tensor([200, 201, 250, 255], dtype=torch.uint8)
        with patch.object(dist_mod, "_require_supported_group", return_value=2):
            work = dist_mod._all_reduce(x, op=torch.distributed.ReduceOp.AVG, group=FakeNcclGroup(), async_op=True)
            work.wait()
            self.assertEqual(x.dtype, torch.uint8)
            self.assertEqual(x.tolist(), [72, 73, 122, 126])

            # Non-NCCL backend (Gloo) is NOT rewritten by the NCCL uint8 wrap-around path
            gloo_g = FakeGlooGroup()
            xg = torch.tensor([200, 201], dtype=torch.uint8)
            dist_mod._all_reduce(xg, op=torch.distributed.ReduceOp.AVG, group=gloo_g)
            self.assertEqual(gloo_g.ops, ["mean"])

            # Uninitialized process_group with nccl_ops merely present must NOT assume NCCL
            mpi_calls = []
            xm = torch.tensor([200, 201], dtype=torch.uint8)
            with patch.object(dist_mod._process_group, "is_initialized", return_value=False),                     patch.object(dist_mod.jt, "compile_extern", __import__("types").SimpleNamespace(nccl_ops=object())),                     patch.object(type(xm), "mpi_all_reduce",
                                 lambda self_t, op: (mpi_calls.append(op) or self_t), create=True):
                dist_mod._all_reduce(xm, op=torch.distributed.ReduceOp.AVG)
            self.assertEqual(mpi_calls, ["mean"])

            b = torch.tensor([True, False], dtype=torch.bool)
            with self.assertRaises(TypeError):
                dist_mod._all_reduce(b, op=torch.distributed.ReduceOp.AVG, group=FakeNcclGroup())

        # Singleton (world_size=1) bool AVG must still raise TypeError (sync and async)
        with patch.object(dist_mod, "_require_supported_group", return_value=1):
            b1 = torch.tensor([True], dtype=torch.bool)
            for async_op in (False, True):
                with self.assertRaises(TypeError):
                    dist_mod._all_reduce(b1, op=torch.distributed.ReduceOp.AVG, async_op=async_op)
                with self.assertRaises(TypeError):
                    dist_mod._all_reduce(b1, op=torch.distributed.ReduceOp.AVG, group=FakeNcclGroup(), async_op=async_op)


if __name__ == "__main__":
    unittest.main()
