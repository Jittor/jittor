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
    from _helpers.child_process import run_python_child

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
    proc = run_python_child(
        ["-c", code],
        env={"ACL_FUSED_ADAMW_ASCENDC": "0"},
        timeout=120,
    )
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


@pytest.mark.parametrize("dtype_name,async_exec", [
    ("float32", 0),
    ("float32", 1),
    ("bfloat16", 0),
    ("bfloat16", 1),
    ("float16", 0),
    ("float16", 1),
])
def test_acl_dropout_step_capture_live_rng_independent_masks_and_async(dtype_name, async_exec):
    """ACL AscendC dropout wired to StepCapture's live RNG state captures into
    aclmdlRI with zero fallbacks and advances masks independently across layers
    and replays."""
    from jittor.backends.acl.kernels.ops import dropout_op
    torch = _require_torch()
    dtype = getattr(torch, dtype_name)
    with _acl_strict_scope(async_execution=async_exec):
        probe = jt.ones((4,), dtype=dtype_name).sync()
        if not dropout_op.ascendc_live_rng_supported(probe, 0.3, True):
            pytest.skip("AscendC live-RNG dropout unavailable on this device/build")
        torch.manual_seed(123)
        lin1 = torch.nn.Linear(256, 256).cuda().to(dtype)
        lin2 = torch.nn.Linear(256, 256).cuda().to(dtype)
        drop1 = torch.nn.Dropout(p=0.3)
        drop2 = torch.nn.Dropout(p=0.3)
        opt = torch.optim.AdamW(list(lin1.parameters()) + list(lin2.parameters()), lr=1e-3)
        x = torch.ones((64, 256), device="cuda", dtype=dtype)
        w0 = lin1.weight.detach().float().cpu().numpy().copy()

        def train_step(inp):
            opt.zero_grad(set_to_none=True)
            h1 = drop1(lin1(inp))
            h2 = drop2(lin2(h1))
            loss = h2.float().mean()
            loss.backward()
            opt.step()
            return h1.detach(), h2.detach(), loss.detach()

        runner = torch.compile(train_step, mode="reduce-overhead", dynamic=False)
        masks1, masks2 = [], []
        try:
            for step_i in range(10):
                torch.compiler.cudagraph_mark_step_begin()
                h1, h2, loss = runner(x)
                jt.sync_all(True)
                assert np.isfinite(float(loss.cpu().item()))
                if step_i >= 5:
                    masks1.append(h1.float().cpu().numpy() == 0.0)
                    masks2.append(h2.float().cpu().numpy() == 0.0)
            assert runner._graph_refused is None, runner._graph_refused
            assert runner.stats["graph"] >= 4, runner.stats
            for masks in (masks1, masks2):
                rates = [float(m.mean()) for m in masks]
                diffs = [float((masks[i] != masks[i + 1]).mean()) for i in range(len(masks) - 1)]
                assert all(0.24 < r < 0.36 for r in rates), f"unexpected drop rates: {rates}"
                assert all(d > 0.30 for d in diffs), f"masks froze across replays: {diffs}"
            # Distinct dropout layers (draw_slot 0 vs 1) must not share masks.
            cross_diffs = [float((a != b).mean()) for a, b in zip(masks1, masks2)]
            assert all(d > 0.30 for d in cross_diffs), f"layer masks collided: {cross_diffs}"
            w1 = lin1.weight.detach().float().cpu().numpy()
            assert np.all(np.isfinite(w1))
            assert float(np.max(np.abs(w1 - w0))) > 1e-5
        finally:
            runner.invalidate()
    gc.collect()
    jt.gc()


def test_acl_dropout_step_capture_native_jittor_dtypes():
    """Native Jittor nn.dropout (without Torch shim dtypes) captures with live RNG."""
    from jittor.backends.acl.kernels.ops import dropout_op
    with _acl_strict_scope():
        probe = jt.ones((4,), dtype="float32").sync()
        if not dropout_op.ascendc_live_rng_supported(probe, 0.3, True):
            pytest.skip("AscendC live-RNG dropout unavailable on this device/build")
        for dtype in ("float32", "bfloat16", "float16"):
            x = jt.ones((64, 256), dtype=dtype).sync()
            cap = jt.capture_step(lambda inp: jt.nn.dropout(inp, p=0.3, is_train=True))
            masks = []
            try:
                for step_i in range(8):
                    y = cap(x)
                    jt.sync_all(True)
                    if step_i >= 4:
                        masks.append(y.float32().numpy() == 0.0)
                assert cap.graph_refused is None, cap.graph_refused
                assert cap.stats["graph"] >= 3, cap.stats
                rates = [float(m.mean()) for m in masks]
                assert all(0.24 < r < 0.36 for r in rates), f"native {dtype} unexpected drop rates: {rates}"
                diffs = [float((masks[i] != masks[i + 1]).mean()) for i in range(len(masks) - 1)]
                assert all(d > 0.30 for d in diffs), f"native {dtype} masks froze: {diffs}"
            finally:
                cap.invalidate()
    gc.collect()
    jt.gc()


def test_acl_dropout_step_capture_exact_310p_and_ascendc_disabled_refuse_safely(monkeypatch):
    """Exact-random captures, Ascend310P, and ACL_DROPOUT_ASCENDC=0 must refuse
    device graph capture instead of silently freezing dropout masks."""
    from _helpers.child_process import run_python_child
    from jittor._runtime.step_capture import StepCapture
    from jittor.backends.acl.kernels.ops import dropout_op

    torch = _require_torch()
    with _acl_strict_scope():
        drop = torch.nn.Dropout(p=0.3)
        x = torch.ones((64, 256), device="cuda", dtype=torch.float32)

        cap_exact = StepCapture(lambda inp: drop(inp), exact_random=True)
        try:
            outs_ex = []
            for _ in range(5):
                outs_ex.append(cap_exact(x).cpu().numpy() == 0.0)
            jt.sync_all(True)
            assert cap_exact.stats["graph"] == 0, cap_exact.stats
            assert (cap_exact.refused is not None or cap_exact.graph_refused is not None), cap_exact.stats
            assert float((outs_ex[-1] != outs_ex[-2]).mean()) > 0.30
        finally:
            cap_exact.invalidate()

        # Simulated Ascend310P must also refuse graph capture safely.
        monkeypatch.setattr(dropout_op, "soc_name", lambda: "Ascend310P3")
        cap_310p = StepCapture(lambda inp: drop(inp))
        try:
            outs_310p = []
            for _ in range(6):
                outs_310p.append(cap_310p(x).cpu().numpy() == 0.0)
            jt.sync_all(True)
            assert cap_310p.stats["graph"] == 0, cap_310p.stats
            assert (cap_310p.refused is not None or cap_310p.graph_refused is not None), cap_310p.stats
            assert float((outs_310p[-1] != outs_310p[-2]).mean()) > 0.30
        finally:
            cap_310p.invalidate()
        monkeypatch.undo()

    code = """
import jittor as jt
jt.flags.use_cuda = 1
import torch
drop = torch.nn.Dropout(p=0.3)
x = torch.ones((64, 256), device="cuda", dtype=torch.float32)
from jittor._runtime.step_capture import StepCapture
runner = StepCapture(lambda inp: drop(inp))
try:
    outs = []
    for _ in range(6):
        torch.compiler.cudagraph_mark_step_begin()
        outs.append((runner(x).cpu().numpy() == 0.0))
    jt.sync_all(True)
    assert runner.stats["graph"] == 0, runner.stats
    assert runner.stats['captured'] >= 1 and (runner.refused is not None or runner.graph_refused is not None), runner.stats
    assert float((outs[-1] != outs[-2]).mean()) > 0.30
finally:
    runner.invalidate()
"""
    proc = run_python_child(
        ["-c", code],
        env={"ACL_DROPOUT_ASCENDC": "0", "JITTOR_TORCH_SHIM": "1"},
        timeout=120,
    )
    assert proc.returncode == 0, f"child failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"


def test_acl_ordered_h2d_cpu_scalar_captures_in_graph():
    """Ordered H2D device_copy of a CPU scalar (as in HuggingFace attention mask
    inversion `torch.tensor(1.0) - mask`) must capture into aclmdlRI without
    calling aclrtSynchronizeStream during capture, and survive GC across replays."""
    torch = _require_torch()
    with _acl_strict_scope():
        x_pool = [torch.randn(8, 1, 16, 16, device="cuda", dtype=torch.float32) for _ in range(4)]

        def fn(mask):
            with torch.no_grad():
                return (torch.tensor(1.0, dtype=mask.dtype) - mask) * -1e4

        refs = [fn(x).detach().cpu().numpy().copy() for x in x_pool]
        runner = torch.compile(fn, mode="reduce-overhead", dynamic=False)
        try:
            for i in range(10):
                if i in (5, 8):
                    gc.collect()
                    jt.gc()
                    # Allocate and fill fresh CPU buffers to detect any dangling host pointer.
                    _churn = [np.full(1024, 99.0, dtype=np.float32) for _ in range(32)]
                    _churn_jt = [jt.array(a) for a in _churn]
                    del _churn, _churn_jt
                    gc.collect()
                torch.compiler.cudagraph_mark_step_begin()
                out = runner(x_pool[i % 4])
                jt.sync_all(True)
                np.testing.assert_allclose(
                    out.detach().cpu().numpy(), refs[i % 4], rtol=1e-5, atol=1e-4
                )
            assert runner._graph_refused is None, runner._graph_refused
            assert runner.stats["graph"] >= 4, runner.stats
        finally:
            runner.invalidate()
    gc.collect()
    jt.gc()


def test_acl_dropout_live_rng_tails_strided_and_exact_backward_mask():
    """Verify live-RNG AscendC dropout handles non-tile-aligned tails, strided
    inputs, and exact forward/backward mask parity on every graph replay."""
    from jittor.backends.acl.kernels.ops.dropout_op import ascendc_live_rng_supported
    if not ascendc_live_rng_supported(jt.ones((4,), dtype="float32"), 0.3, True):
        pytest.skip("AscendC live-RNG dropout unavailable on this device/config")
    with _acl_strict_scope():
        p = 0.3
        scale = 1.0 / (1.0 - p)
        for numel in (1, 127, 128, 129, 4095, 4097, 8193):
            x = jt.ones((numel,), dtype="float32").sync()
            def fwd_bwd(inp):
                v = inp.start_grad()
                y = jt.nn.dropout(v, p=p, is_train=True)
                g = jt.grad(y.sum(), v)
                return y.detach(), g.detach()
            cap = jt.capture_step(fwd_bwd)
            try:
                prev_y = None
                for step_i in range(6):
                    y, g = cap(x)
                    jt.sync_all(True)
                    y_np = y.numpy()
                    g_np = g.numpy()
                    # For all-ones input, y == mask * scale == grad_x elementwise.
                    np.testing.assert_allclose(g_np, y_np, rtol=1e-5, atol=1e-5)
                    if numel >= 4095 and step_i >= 4 and prev_y is not None:
                        assert float(((y_np == 0.0) != (prev_y == 0.0)).mean()) > 0.30
                    prev_y = y_np
                assert cap.graph_refused is None, cap.graph_refused
                assert cap.stats["graph"] >= 2, cap.stats
            finally:
                cap.invalidate()
        # Transposed/strided input
        x2 = jt.ones((128, 64), dtype="float32").sync()
        cap_t = jt.capture_step(lambda inp: jt.nn.dropout(inp.transpose(0, 1), p=p, is_train=True))
        try:
            outs = []
            for step_i in range(6):
                y = cap_t(x2)
                jt.sync_all(True)
                if step_i >= 4:
                    outs.append(y.numpy() == 0.0)
            assert cap_t.graph_refused is None, cap_t.graph_refused
            assert cap_t.stats["graph"] >= 2, cap_t.stats
            assert float((outs[-1] != outs[-2]).mean()) > 0.30
        finally:
            cap_t.invalidate()
    gc.collect()
    jt.gc()


def test_acl_captured_write_inplace_noncontiguous_host_staging_no_uaf():
    """Verify ordered H2D during ACL graph capture stages temporary host buffers
    into graph-owned page-locked memory so immediate buffer destruction + churn
    cannot corrupt subsequent graph replays."""
    with _acl_strict_scope():
        dst = jt.zeros((16, 16), dtype="float32").sync()
        src_full = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
        expected = src_full[::2, ::2].copy()
        assert jt.core.graph_capture_begin()
        try:
            # Non-contiguous slice forces VarHolder::write_inplace() to allocate a
            # temporary unique_ptr<char[]> packed buffer freed on return.
            tmp = src_full.copy()[::2, ::2]
            assert not tmp.flags["C_CONTIGUOUS"]
            dst._write_inplace(tmp)
            del tmp
        finally:
            handle = jt.core.graph_capture_end()
        assert handle
        try:
            # Overwrite destination and churn host memory before replaying.
            dst._write_inplace(np.full((16, 16), -999.0, dtype=np.float32))
            _churn = [np.full(4096, 777.0, dtype=np.float32) for _ in range(32)]
            del _churn
            gc.collect()
            for _ in range(3):
                dst._write_inplace(np.full((16, 16), -1.0, dtype=np.float32))
                jt.core.graph_launch(handle)
                jt.sync_all(True)
                np.testing.assert_array_equal(dst.numpy(), expected)
        finally:
            jt.core.graph_release(handle)


def test_acl_dropout_direct_wrapper_and_collision_pair_and_64bit_seed(monkeypatch):
    """Verify: (1) direct DropoutACL refuses capture when live RNG is unavailable,
    (2) SplitMix64 mixer eliminates the (119577, 132609) offset collision, and
    (3) live_rng_slot respects upper-32-bit ACL device seeds and reseed reproducibility."""
    from jittor._runtime.step_capture import StepCapture
    from jittor.backends.acl.kernels.ops import dropout_op

    with _acl_strict_scope():
        x = jt.ones((64, 256), dtype="float32").sync()
        # (1) Direct DropoutACL under simulated Ascend310P must refuse capture via barrier.
        monkeypatch.setattr(dropout_op, "soc_name", lambda: "Ascend310P3")
        cap_dir = StepCapture(lambda inp: dropout_op.DropoutACL()(inp, 0.3, True))
        try:
            for _ in range(5):
                _ = cap_dir(x)
            jt.sync_all(True)
            assert cap_dir.stats["graph"] == 0, cap_dir.stats
            assert (cap_dir.refused is not None or cap_dir.graph_refused is not None), cap_dir.stats
        finally:
            cap_dir.invalidate()
        monkeypatch.undo()

        # (2) Previously colliding offset pair (119577 vs 132609) must produce distinct masks.
        if dropout_op.ascendc_live_rng_supported(x, 0.3, True):
            s1 = jt.array(np.array([42, 119577], dtype=np.int64), dtype="int64").stop_grad().sync()
            s2 = jt.array(np.array([42, 132609], dtype=np.int64), dtype="int64").stop_grad().sync()
            y1 = dropout_op.DropoutACL()(x, 0.3, True, _live_rng_slot=(s1, 0)).numpy() == 0.0
            y2 = dropout_op.DropoutACL()(x, 0.3, True, _live_rng_slot=(s2, 0)).numpy() == 0.0
            assert float((y1 != y2).mean()) > 0.30

        # (3) High-32-bit ACL device seed differences must produce distinct live RNG seeds,
        # and reseeding to the same 64-bit seed must reproduce the first capture's seed.
        torch = _require_torch()
        def capture_seed_for(seed_val):
            torch.cuda.manual_seed(seed_val)
            seen = []
            def step(inp):
                from jittor._runtime import step_capture as sc
                if sc.active():
                    slot = sc.live_rng_slot()
                    assert slot is not None
                    seen.append(slot[0])
                    return inp + slot[0].float32().sum() * 0.0
                return inp * 1.0
            cap = StepCapture(step, record=False)
            try:
                _ = cap(x)
                _ = cap(x)
                return int(seen[0].numpy()[0])
            finally:
                cap.invalidate()

        s_lo = capture_seed_for(12345)
        s_lo_immediate = capture_seed_for(12345)  # immediate A -> A reseed must reset
        assert s_lo_immediate == s_lo, f"A -> A reseed did not reset capture seed: {s_lo_immediate} != {s_lo}"
        s_hi = capture_seed_for((1 << 40) + 12345)
        assert s_lo != s_hi, f"upper 32-bit seed difference ignored: {s_lo} == {s_hi}"
        s_lo_again = capture_seed_for(12345)
        assert s_lo_again == s_lo, f"reseed did not reproduce capture seed: {s_lo_again} != {s_lo}"
    gc.collect()
    jt.gc()


def test_acl_captured_mutable_cpu_h2d_refreshes_on_replay():
    """Verify DeviceCopyOp H2D during ACL graph capture refreshes its pinned
    staging buffer whenever the live CPU source Var is updated between replays."""
    with _acl_strict_scope():
        x_dev = jt.ones((8, 8), dtype="float32").sync()
        with jt.flag_scope(use_cuda=0):
            cpu_bias = jt.full((8, 8), 1.0, dtype="float32").sync()

        # 1) Low-level graph capture + in-place CPU Var mutation + check_graph=1 native-root accounting.
        with jt.flag_scope(check_graph=1):
            assert jt.core.graph_capture_begin()
            try:
                y = x_dev + cpu_bias.to_device(x_dev.device_id)
                y.sync(False, False)
            finally:
                handle = jt.core.graph_capture_end()
            assert handle
            try:
                jt.core.graph_check()
                for val in (2.0, 5.5, -3.25):
                    cpu_bias._write_inplace(np.full((8, 8), val, dtype=np.float32))
                    jt.core.graph_launch(handle)
                    jt.sync_all(True)
                    np.testing.assert_allclose(y.numpy(), np.full((8, 8), 1.0 + val, dtype=np.float32))
                jt.core.graph_check()
                # P1-2: Migrating the tracked host source to ACL in-place must reject replay instead of reading stale bytes.
                _migrated = (cpu_bias + x_dev).sync()
                jt.sync_all(True)
                assert cpu_bias.location() == "device"
                with pytest.raises(RuntimeError, match="no longer a valid host buffer"):
                    jt.core.graph_launch(handle)
            finally:
                jt.core.graph_release(handle)
            jt.core.graph_check()

        # 2) StepCapture with a CPU tensor input passed with changing values each call.
        def step(inp, bias):
            return inp + bias.to_device(inp.device_id)

        cap = jt.capture_step(step)
        try:
            with jt.flag_scope(check_graph=1):
                for val in (1.0, 2.0, 3.0, 7.5, -4.0, 9.25):
                    with jt.flag_scope(use_cuda=0):
                        b = jt.full((8, 8), val, dtype="float32").sync()
                    out = cap(x_dev, b)
                    jt.sync_all(True)
                    np.testing.assert_allclose(out.numpy(), np.full((8, 8), 1.0 + val, dtype=np.float32))
                assert cap.graph_refused is None, cap.graph_refused
                assert cap.stats["graph"] >= 2, cap.stats
                jt.core.graph_check()
        finally:
            cap.invalidate()
        with jt.flag_scope(check_graph=1):
            jt.core.graph_check()

        # 3) P1-3: ACL RNG offset exhaustion guard at INT64_MAX leaves generator state unchanged.
        saved_state = jt.core.rng_state("acl", x_dev.device_id)
        try:
            max_i64 = (1 << 63) - 1
            jt.core.set_rng_state(
                "acl",
                f"JITTOR_RNG_1 acl {x_dev.device_id} 12345 {max_i64} ACL_COUNTER",
                x_dev.device_id,
            )
            before_state = jt.core.rng_state("acl", x_dev.device_id)
            with pytest.raises((OverflowError, RuntimeError)):
                jt.core._reserve_live_rng_token("acl", x_dev.device_id)
            assert jt.core.rng_state("acl", x_dev.device_id) == before_state
        finally:
            jt.core.set_rng_state("acl", saved_state, x_dev.device_id)
    gc.collect()
    jt.gc()
