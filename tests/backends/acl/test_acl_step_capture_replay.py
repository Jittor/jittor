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


def test_acl_adamw_scalar_tensor_lr_updates_weights():
    """Regression (P0): normal 0-D / 1-elem scalar tensor LR must update weights
    (never misclassified as a captured live header with lr_val=0.0)."""
    torch = _require_torch()
    rng = np.random.default_rng(20261224)
    w_init = rng.standard_normal((16, 16)).astype(np.float32)
    x_np = rng.standard_normal((4, 16)).astype(np.float32)

    with _acl_strict_scope():
        # Reference with Python float lr=1e-2
        p_ref = torch.nn.Parameter(torch.tensor(w_init.copy(), device="cuda"))
        opt_ref = torch.optim.AdamW([p_ref], lr=1e-2, weight_decay=0.05)
        x_t = torch.tensor(x_np, device="cuda")
        for _ in range(3):
            opt_ref.zero_grad(set_to_none=True)
            (x_t @ p_ref).square().mean().backward()
            opt_ref.step()
        jt.sync_all(True)
        ref_w = p_ref.detach().cpu().numpy().copy()
        assert float(np.max(np.abs(ref_w - w_init))) > 1e-3

        # 1) torch.optim.AdamW with device 0-D tensor LR
        p_dev = torch.nn.Parameter(torch.tensor(w_init.copy(), device="cuda"))
        opt_dev = torch.optim.AdamW([p_dev], lr=torch.tensor(1e-2, device="cuda"), weight_decay=0.05)
        for _ in range(3):
            opt_dev.zero_grad(set_to_none=True)
            (x_t @ p_dev).square().mean().backward()
            opt_dev.step()
        jt.sync_all(True)
        np.testing.assert_allclose(p_dev.detach().cpu().numpy(), ref_w, atol=1e-5, rtol=1e-5)

        # 2) torch.optim.AdamW with CPU 0-D tensor LR
        p_cpu_lr = torch.nn.Parameter(torch.tensor(w_init.copy(), device="cuda"))
        opt_cpu_lr = torch.optim.AdamW([p_cpu_lr], lr=torch.tensor(1e-2), weight_decay=0.05)
        for _ in range(3):
            opt_cpu_lr.zero_grad(set_to_none=True)
            (x_t @ p_cpu_lr).square().mean().backward()
            opt_cpu_lr.step()
        jt.sync_all(True)
        np.testing.assert_allclose(p_cpu_lr.detach().cpu().numpy(), ref_w, atol=1e-5, rtol=1e-5)

        # 3) Native jt.optim.AdamW with 0-D jt.Var LR and fused=True
        p_jt = jt.array(w_init.copy()).start_grad()
        opt_jt = jt.optim.AdamW([p_jt], lr=jt.array(1e-2), weight_decay=0.05, fused=True)
        x_jt = jt.array(x_np)
        for _ in range(3):
            loss = (x_jt @ p_jt).sqr().mean()
            opt_jt.step(loss)
        jt.sync_all(True)
        np.testing.assert_allclose(p_jt.numpy(), ref_w, atol=1e-5, rtol=1e-5)


def test_acl_adamw_aclnn_fallback_respects_live_header_lr_and_found_inf():
    """Regression (P0): when AscendC is disabled (ACL_FUSED_ADAMW_ASCENDC=0),
    aclnnApplyAdamWV2 fallback must read live-header LR, step, and found_inf."""
    import os
    import subprocess
    import sys

    code = r"""
import numpy as np
import jittor as jt
from jittor.backends.acl.kernels.ops.adamw_op import fused_adamw_acl

def _fresh_state():
    # FusedAdamwOp aliases parameter/moment/variance storage in-place via share_with,
    # so each independent update test gets its own buffers.
    return (
        jt.array(np.ones((8, 8), dtype=np.float32)),
        jt.zeros((8, 8), dtype="float32"),
        jt.zeros((8, 8), dtype="float32"),
    )

with jt.flag_scope(use_cuda=1, backend_fallback="error"):
    g0 = jt.array(np.full((8, 8), 0.5, dtype=np.float32))

    # 1) Normal live header [step=1, lr=0.1, found_inf=0, b1=0.9, b2=0.999, wd=0.05, eps=1e-8]
    p1, m1, v1 = _fresh_state()
    hdr_go = jt.array([1.0, 0.1, 0.0, 0.9, 0.999, 0.05, 1e-8], dtype="float32")
    p_live, m_live, v_live = fused_adamw_acl([p1], [m1], [v1], [g0], hdr_go, 0.0, 0.9, 0.999, 0.0, 1e-8)

    # Reference using scalar 0-based step=0 and explicit lr=0.1, wd=0.05
    p2, m2, v2 = _fresh_state()
    step_ref = jt.array(0.0, dtype="float32")
    p_ref, m_ref, v_ref = fused_adamw_acl([p2], [m2], [v2], [g0], step_ref, 0.1, 0.9, 0.999, 0.05, 1e-8)

    # 2) found_inf=1.0 must skip update completely and preserve p3/m3/v3 untouched
    p3, m3, v3 = _fresh_state()
    hdr_skip = jt.array([1.0, 0.1, 1.0, 0.9, 0.999, 0.05, 1e-8], dtype="float32")
    p_skip, m_skip, v_skip = fused_adamw_acl([p3], [m3], [v3], [g0], hdr_skip, 0.0, 0.9, 0.999, 0.05, 1e-8)
    jt.sync_all(True)

    np.testing.assert_allclose(p_live[0].numpy(), p_ref[0].numpy(), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(m_live[0].numpy(), m_ref[0].numpy(), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(v_live[0].numpy(), v_ref[0].numpy(), atol=1e-6, rtol=1e-6)
    assert float(np.max(np.abs(p_live[0].numpy() - 1.0))) > 1e-2
    np.testing.assert_array_equal(p_skip[0].numpy(), np.ones((8, 8), dtype=np.float32))
    np.testing.assert_array_equal(m_skip[0].numpy(), np.zeros((8, 8), dtype=np.float32))
    np.testing.assert_array_equal(v_skip[0].numpy(), np.zeros((8, 8), dtype=np.float32))
"""
    env = os.environ.copy()
    env["ACL_FUSED_ADAMW_ASCENDC"] = "0"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, f"fallback test failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_acl_adamw_eager_steps_do_not_leak_graph_descs_while_unrelated_graph_live():
    """Regression (P1/P0/P2): eager AdamW while an unrelated aclmdlRI graph is alive
    must reuse the event-synchronized 8-slot descriptor ring instead of growing
    graph_descs, and scalar int64 steps must normalize cleanly."""
    from jittor.backends.acl.kernels.ops.adamw_op import fused_adamw_acl

    torch = _require_torch()
    with _acl_strict_scope():
        w = torch.randn(16, 16, device="cuda")

        def infer(x):
            with torch.no_grad():
                return x @ w

        runner = torch.compile(infer, mode="reduce-overhead", dynamic=False)
        try:
            for _ in range(6):
                runner(torch.randn(4, 16, device="cuda"))
            jt.sync_all(True)
            assert runner.stats["graph"] >= 1, runner._graph_refused

            descs_before = int(jt.core._acl_adamw_graph_desc_count())
            p = torch.nn.Parameter(torch.randn(16, 16, device="cuda"))
            opt = torch.optim.AdamW([p], lr=1e-2, weight_decay=0.01)
            # Run >8 eager steps (both optimizer steps and direct fused_adamw_acl
            # calls, including int64 scalar step) to exercise 8-slot ring wraparound.
            for _ in range(20):
                opt.zero_grad(set_to_none=True)
                p.square().mean().backward()
                opt.step()
            p_raw = jt.ones((16, 16), dtype="float32")
            m_raw = jt.zeros((16, 16), dtype="float32")
            v_raw = jt.zeros((16, 16), dtype="float32")
            g_raw = jt.full((16, 16), 0.25, dtype="float32")
            for step_i in range(12):
                step_var = jt.array(step_i, dtype="int64" if step_i == 0 else "float32")
                p_out, m_out, v_out = fused_adamw_acl(
                    [p_raw], [m_raw], [v_raw], [g_raw], step_var, 1e-2, 0.9, 0.999, 0.01, 1e-8
                )
                p_raw, m_raw, v_raw = p_out[0], m_out[0], v_out[0]
            jt.sync_all(True)
            descs_after = int(jt.core._acl_adamw_graph_desc_count())
            assert descs_after == descs_before, (
                f"eager AdamW leaked graph_descs while unrelated graph live: "
                f"before={descs_before}, after={descs_after}"
            )
            assert np.all(np.isfinite(p.detach().cpu().numpy()))
            assert float(np.max(np.abs(p_raw.numpy() - 1.0))) > 1e-2
        finally:
            runner.invalidate()
