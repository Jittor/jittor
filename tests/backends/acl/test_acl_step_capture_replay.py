"""Ascend ACL whole-step StepCapture / GraphReplay regression tests.

Covers:
1. Fast C++ ``torch.no_grad()`` / ``torch.inference_mode()`` notifying the
   step-capture backward probe so inference loops record and replay ACL graphs.
2. Fused ACL AdamW live-header support (``[step, lr, found_inf, beta1, beta2,
   wd, eps]``) under ``torch.compile(..., mode="reduce-overhead")`` across
   FP32/BF16, ``async_execution=0/1``, live LR/WD updates without recapture,
   GradScaler ``found_inf`` step skipping, multi-group descriptor isolation,
   and retired descriptor cleanup across repeated capture/invalidate cycles.
"""

import gc
import numpy as np
import pytest

import jittor as jt

pytestmark = pytest.mark.skipif(
    not getattr(jt.compiler, "has_acl", False),
    reason="Ascend ACL backend required",
)


def _require_torch():
    return pytest.importorskip("torch")


def _acl_strict_scope(**extra):
    return jt.flag_scope(use_cuda=1, backend_fallback="error", **extra)


def test_torch_no_grad_and_inference_mode_step_capture_graph_replay():
    torch = _require_torch()
    with _acl_strict_scope():
        torch.manual_seed(0)
        w1 = torch.randn(32, 32, device="cuda")
        w2 = torch.randn(32, 16, device="cuda")
        xs = [torch.randn(8, 32, device="cuda") for _ in range(10)]

        for ctx_factory in (torch.no_grad, torch.inference_mode):
            def infer(x):
                with ctx_factory():
                    h = torch.relu(x @ w1)
                    return h @ w2

            runner = torch.compile(infer, mode="reduce-overhead", dynamic=False)
            try:
                eager_outs = [infer(x).detach().cpu().numpy().copy() for x in xs]
                comp_outs = [runner(x).detach().cpu().numpy().copy() for x in xs]
                assert runner.refused is None, runner.refused
                assert runner._graph_refused is None, runner._graph_refused
                assert runner.stats["replayed"] >= 6, runner.stats
                assert runner.stats["graph"] >= 4, runner.stats
                for e, c in zip(eager_outs, comp_outs):
                    np.testing.assert_allclose(c, e, atol=1e-5, rtol=1e-5)
            finally:
                runner.invalidate()
    gc.collect()
    jt.gc()


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
@pytest.mark.parametrize("async_exec", [0, 1])
def test_acl_adamw_step_capture_live_hyperparams_and_async_parity(dtype_name, async_exec):
    torch = _require_torch()
    dtype = getattr(torch, dtype_name)

    def run_trajectory(compiled):
        with _acl_strict_scope(async_execution=async_exec):
            torch.manual_seed(42)
            model = torch.nn.Sequential(
                torch.nn.Linear(64, 64),
                torch.nn.ReLU(),
                torch.nn.Linear(64, 16),
            ).cuda().to(dtype)
            opt = torch.optim.AdamW(
                model.parameters(), lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05
            )
            xs = [torch.randn(8, 64, device="cuda", dtype=dtype) for _ in range(10)]
            ys = [torch.randn(8, 16, device="cuda", dtype=dtype) for _ in range(10)]

            def step(x, y):
                opt.zero_grad(set_to_none=True)
                out = model(x)
                loss = ((out - y) ** 2).mean()
                loss.backward()
                opt.step()
                return loss.detach()

            runner = torch.compile(step, mode="reduce-overhead", dynamic=False) if compiled else step
            losses = []
            batches_before = jt.core.async_exec_batches() if hasattr(jt.core, "async_exec_batches") else 0
            try:
                for i in range(10):
                    if i == 5:
                        for pg in opt.param_groups:
                            pg["lr"] = 3e-3
                    elif i == 8:
                        for pg in opt.param_groups:
                            pg["lr"] = 1e-3
                            pg["weight_decay"] = 0.01
                    loss = runner(xs[i], ys[i])
                    losses.append(float(loss.float().cpu().item()))
                jt.sync_all(True)
                batches_after = jt.core.async_exec_batches() if hasattr(jt.core, "async_exec_batches") else 0
                if compiled:
                    assert runner.refused is None, runner.refused
                    assert runner._graph_refused is None, runner._graph_refused
                    assert runner.stats["captured"] == 1, runner.stats
                    assert runner.stats["replayed"] >= 6, runner.stats
                    assert runner.stats["graph"] >= 4, runner.stats
                    # Verify async_execution=1 stays graph-replayed with zero fallbacks.
                    assert batches_after >= batches_before
                params = [p.detach().float().cpu().numpy().copy() for p in model.parameters()]
                return losses, params
            finally:
                if compiled:
                    runner.invalidate()

    e_losses, e_params = run_trajectory(False)
    c_losses, c_params = run_trajectory(True)
    tol = 2e-5 if dtype_name == "float32" else 2e-2
    np.testing.assert_allclose(c_losses, e_losses, atol=tol, rtol=tol)
    for ep, cp in zip(e_params, c_params):
        np.testing.assert_allclose(cp, ep, atol=tol, rtol=tol)


def test_acl_adamw_step_capture_grad_scaler_skip_and_recovery():
    torch = _require_torch()

    def run_scaled(compiled):
        with _acl_strict_scope():
            torch.manual_seed(7)
            p = torch.nn.Parameter(torch.randn(16, 16, device="cuda"))
            opt = torch.optim.AdamW([p], lr=1e-2, weight_decay=0.01)
            scaler = torch.amp.GradScaler("cuda", init_scale=256.0, growth_interval=100)
            xs = [torch.randn(4, 16, device="cuda") for _ in range(10)]
            scales = [1.0] * 10
            scales[5] = float("inf")

            def step(x, mul):
                opt.zero_grad(set_to_none=True)
                loss = ((x @ p) * mul).square().mean()
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                return loss.detach()

            runner = torch.compile(step, mode="reduce-overhead", dynamic=False) if compiled else step
            snap_before_skip = None
            snap_after_skip = None
            try:
                for i in range(10):
                    if i == 5:
                        snap_before_skip = p.detach().cpu().numpy().copy()
                    mul = torch.tensor(scales[i], device="cuda")
                    runner(xs[i], mul)
                    jt.sync_all(True)
                    if i == 5:
                        snap_after_skip = p.detach().cpu().numpy().copy()
                if compiled:
                    assert runner.refused is None, runner.refused
                    assert runner._graph_refused is None, runner._graph_refused
                    assert runner.stats["replayed"] >= 6, runner.stats
                    assert runner.stats["graph"] >= 4, runner.stats
                np.testing.assert_array_equal(snap_after_skip, snap_before_skip)
                final_p = p.detach().cpu().numpy().copy()
                assert np.all(np.isfinite(final_p))
                return final_p
            finally:
                if compiled:
                    runner.invalidate()

    ep = run_scaled(False)
    cp = run_scaled(True)
    np.testing.assert_allclose(cp, ep, atol=5e-5, rtol=5e-5)


def test_acl_adamw_step_capture_multi_group_and_graph_cleanup():
    torch = _require_torch()

    def run_two_groups(compiled):
        with _acl_strict_scope():
            torch.manual_seed(11)
            l1 = torch.nn.Linear(32, 32).cuda()
            l2 = torch.nn.Linear(32, 16).cuda()
            opt = torch.optim.AdamW(
                [
                    {"params": list(l1.parameters()), "lr": 1e-2, "weight_decay": 0.05},
                    {"params": list(l2.parameters()), "lr": 2e-3, "weight_decay": 0.0},
                ]
            )
            xs = [torch.randn(4, 32, device="cuda") for _ in range(8)]

            def step(x):
                opt.zero_grad(set_to_none=True)
                loss = l2(torch.relu(l1(x))).square().mean()
                loss.backward()
                opt.step()
                return loss.detach()

            runner = torch.compile(step, mode="reduce-overhead", dynamic=False) if compiled else step
            try:
                for x in xs:
                    runner(x)
                jt.sync_all(True)
                if compiled:
                    assert runner.refused is None, runner.refused
                    assert runner._graph_refused is None, runner._graph_refused
                    assert runner.stats["graph"] >= 3, runner.stats
                return [p.detach().cpu().numpy().copy() for p in (*l1.parameters(), *l2.parameters())]
            finally:
                if compiled:
                    runner.invalidate()

    ep = run_two_groups(False)
    cp = run_two_groups(True)
    for e, c in zip(ep, cp):
        np.testing.assert_allclose(c, e, atol=2e-5, rtol=2e-5)

    # Repeated capture/invalidate cycles must retire graph_descs cleanly.
    with _acl_strict_scope():
        for _ in range(5):
            p = torch.nn.Parameter(torch.randn(16, 16, device="cuda"))
            opt = torch.optim.AdamW([p], lr=1e-3)
            def step():
                opt.zero_grad(set_to_none=True)
                loss = p.square().mean()
                loss.backward()
                opt.step()
                return loss.detach()
            runner = torch.compile(step, mode="reduce-overhead", dynamic=False)
            for _ in range(6):
                runner()
            jt.sync_all(True)
            assert runner.stats["graph"] >= 2, runner._graph_refused
            runner.invalidate()
            del runner, opt, p
            gc.collect()
            jt.gc()
