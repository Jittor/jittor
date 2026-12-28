"""Focused CUDA regression tests for RLHF vocab-scale softmax/gather/logsumexp/entropy paths."""
import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for RLHF vocab-scale loss tests",
)


def _fallback_count():
    fn = getattr(jt.core, "backend_fallback_count", None)
    if fn is None:
        fn = getattr(jt, "backend_fallback_count", None)
    return int(fn()) if callable(fn) else 0


def _ref_log_softmax_np(x_np):
    x64 = x_np.astype(np.float64)
    m = np.max(x64, axis=-1, keepdims=True)
    shifted = x64 - m
    lse = m + np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return x64 - lse


@pytest.mark.parametrize("dtype,tol_y,tol_g", [
    (torch.float32, 2e-5, 2e-5),
    # At |log_prob| ~ 10, 0.5 ULP of bfloat16 is 0.03125
    (torch.bfloat16, 4e-2, 2e-2),
    (torch.float16, 1e-2, 5e-3),
])
@pytest.mark.parametrize("k", [1, 4])
def test_log_softmax_gather_fused_fwd_bwd_parity(dtype, tol_y, tol_g, k):
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(101 + k)
        B, S, V = 2, 17, 4103  # unaligned width > 4096
        x_np = rng.standard_normal((B, S, V)).astype(np.float32)
        idx_np = rng.integers(0, V, (B, S, k))
        if k > 1:
            # Force duplicate indices inside the same row to verify gradient accumulation
            idx_np[:, :, 1] = idx_np[:, :, 0]
        w_np = rng.standard_normal((B, S, k)).astype(np.float32)

        fb0 = _fallback_count()
        x = torch.tensor(x_np, device="cuda", dtype=dtype).requires_grad_(True)
        idx = torch.tensor(idx_np, device="cuda", dtype=torch.long)
        w = torch.tensor(w_np, device="cuda", dtype=torch.float32)

        y = F.log_softmax(x, dim=-1).gather(dim=-1, index=idx)
        assert y.device.type == "cuda"
        assert y.dtype == dtype
        g = torch.autograd.grad((y.float() * w).sum(), (x,))[0]
        assert g.device.type == "cuda"
        assert g.dtype == dtype
        jt.sync_all(True)
        assert _fallback_count() == fb0

        # Analytic FP64 reference evaluated on quantized input values
        xq = x.detach().float().cpu().numpy().astype(np.float64)
        lsm = _ref_log_softmax_np(xq)
        p = np.exp(lsm)
        y_ref = np.take_along_axis(lsm, idx_np, axis=-1)
        w64 = w_np.astype(np.float64)
        row_wsum = np.sum(w64, axis=-1, keepdims=True)
        g_ref = -p * row_wsum
        for b in range(B):
            for s in range(S):
                for j in range(k):
                    g_ref[b, s, idx_np[b, s, j]] += w64[b, s, j]

        assert np.max(np.abs(y.detach().float().cpu().numpy() - y_ref)) < tol_y
        assert np.max(np.abs(g.detach().float().cpu().numpy() - g_ref)) < tol_g

        # Also verify no_grad K-gather fused path
        with torch.no_grad():
            y_ng = F.log_softmax(x.detach(), dim=-1).gather(dim=-1, index=idx)
            assert np.max(np.abs(y_ng.float().cpu().numpy() - y_ref)) < tol_y

        # Cross-check CUDA fused/bounded-fallback paths against Jittor CPU execution
        if dtype == torch.float32:
            xc_np = rng.standard_normal((2, 4, 1024)).astype(np.float32)
            ic_np = rng.integers(0, 1024, (2, 4, k))
            wc_np = rng.standard_normal((2, 4, k)).astype(np.float32)
            x_cu = torch.tensor(xc_np, device="cuda", dtype=torch.float32).requires_grad_(True)
            y_cu = F.log_softmax(x_cu, dim=-1).gather(dim=-1, index=torch.tensor(ic_np, device="cuda", dtype=torch.long))
            g_cu = torch.autograd.grad((y_cu * torch.tensor(wc_np, device="cuda")).sum(), (x_cu,))[0]
            with jt.flag_scope(use_cuda=0):
                x_cp = torch.tensor(xc_np, device="cpu", dtype=torch.float32).requires_grad_(True)
                y_cp = F.log_softmax(x_cp, dim=-1).gather(dim=-1, index=torch.tensor(ic_np, device="cpu", dtype=torch.long))
                g_cp = torch.autograd.grad((y_cp * torch.tensor(wc_np, device="cpu")).sum(), (x_cp,))[0]
                np.testing.assert_allclose(y_cu.detach().cpu().numpy(), y_cp.detach().numpy(), rtol=2e-5, atol=2e-5)
                np.testing.assert_allclose(g_cu.detach().cpu().numpy(), g_cp.detach().numpy(), rtol=2e-5, atol=2e-5)


def test_log_softmax_gather_unit_batch_slice_unwrap_and_hooks():
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((1, 32, 4096)).astype(np.float32)
        idx_np = rng.integers(0, 4096, (1, 32, 1))

        # 1. Finished B=1 tensor iterated with zip (TRL pattern)
        x = torch.tensor(x_np, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
        idx = torch.tensor(idx_np, device="cuda", dtype=torch.long)
        jt.sync_all(True)

        rows = []
        for row_logits, row_labels in zip(x, idx):
            rows.append(F.log_softmax(row_logits, dim=-1).gather(dim=-1, index=row_labels))
        y = torch.stack(rows)
        g = torch.autograd.grad(y.float().sum(), (x,))[0]
        assert g.shape == x.shape and g.device.type == "cuda"

        # Compare against non-sliced direct reshape
        x2 = torch.tensor(x_np, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
        y2 = F.log_softmax(x2, dim=-1).gather(dim=-1, index=idx)
        g2 = torch.autograd.grad(y2.float().sum(), (x2,))[0]
        assert float((y.float() - y2.float()).abs().max().item()) == 0.0
        assert float((g.float() - g2.float()).abs().max().item()) == 0.0

        # 2. retains_grad on row slice must NOT be bypassed
        x3 = torch.tensor(x_np, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
        jt.sync_all(True)
        row0 = x3[0]
        row0.retain_grad()
        out = F.log_softmax(row0, dim=-1).gather(dim=-1, index=idx[0])
        out.float().sum().backward()
        assert row0.grad is not None
        assert float((row0.grad.float() - g2[0].float()).abs().max().item()) == 0.0


def test_log_softmax_gather_multi_consumer_and_noncontig_index():
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(13)
        x_np = rng.standard_normal((2, 16, 4096)).astype(np.float32)
        idx_np = rng.integers(0, 4096, (2, 16, 2))

        x = torch.tensor(x_np, device="cuda", dtype=torch.float32).requires_grad_(True)
        idx = torch.tensor(idx_np, device="cuda", dtype=torch.int32)
        idx_nc = idx.transpose(0, 1).contiguous().transpose(0, 1)[:, :, :1]
        lp = F.log_softmax(x, dim=-1)
        sel = lp.gather(dim=-1, index=idx_nc)
        loss = sel.sum() + 0.01 * lp.sum()
        g = torch.autograd.grad(loss, (x,))[0]

        x_ref = torch.tensor(x_np, device="cuda", dtype=torch.float32).requires_grad_(True)
        lp_ref = F.log_softmax(x_ref, dim=-1)
        lp_ref.sync()
        sel_ref = lp_ref.gather(dim=-1, index=idx_nc)
        loss_ref = sel_ref.sum() + 0.01 * lp_ref.sum()
        g_ref = torch.autograd.grad(loss_ref, (x_ref,))[0]

        assert float((sel - sel_ref).abs().max().item()) < 2e-5
        assert float((g - g_ref).abs().max().item()) < 2e-5


def test_log_softmax_gather_zero_vocab_intermediate_vram():
    with jt.flag_scope(use_cuda=1):
        S, V = 512, 151936
        x = torch.zeros(S, V, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
        idx = torch.randint(0, V, (S, 1), device="cuda", dtype=torch.long)
        jt.sync_all(True)
        jt.gc()
        base_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()

        y = F.log_softmax(x, dim=-1).gather(dim=-1, index=idx)
        g = torch.autograd.grad(y.float().sum(), (x,))[0]
        jt.sync_all(True)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        delta_mb = peak_mb - base_mb
        # Grad is 148.4 MiB; without fusion, materializing log_softmax adds another >=148.4 MiB (>=297 MiB delta).
        assert delta_mb < 200.0, f"Unexpected vocab intermediate VRAM delta: {delta_mb:.1f} MiB (base={base_mb:.1f}, peak={peak_mb:.1f})"
        del y, g, x, idx


@pytest.mark.parametrize("width", [4099, 70003])
def test_large_vocab_softmax_and_log_softmax_edge_cases(width):
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(width)
        x_np = rng.standard_normal((3, width)).astype(np.float32)
        x_np[1, 0] = np.nan
        x_np[2, :] = -np.inf

        for is_log in (False, True):
            fn = F.log_softmax if is_log else F.softmax
            x = torch.tensor(x_np, device="cuda", dtype=torch.float32).requires_grad_(True)
            y = fn(x, dim=-1)
            g = torch.autograd.grad(y[0].sum(), (x,))[0]
            y_cpu = y.detach().cpu().numpy()
            assert np.all(np.isnan(y_cpu[1]))
            assert np.all(np.isnan(y_cpu[2]))
            ref0 = _ref_log_softmax_np(x_np[0:1])[0]
            if not is_log:
                ref0 = np.exp(ref0)
            assert np.max(np.abs(y_cpu[0] - ref0)) < 2e-5
            assert np.all(np.isfinite(g[0].detach().cpu().numpy()))


def test_torch_logsumexp_f32_online_edge_cases_and_grad():
    with jt.flag_scope(use_cuda=1):
        from jittor._runtime.dispatch import override_kernel, select_kernel
        rng = np.random.default_rng(99)
        # Odd unaligned width > 32768 so nn.torch_logsumexp_last online FP32 kernel is selected
        x_np = rng.standard_normal((5, 131073)).astype(np.float32)
        x_np[1, 7] = np.nan
        x_np[2, 13] = np.inf
        x_np[3, :] = -np.inf
        x_np[4, 5] = -np.inf

        x = torch.tensor(x_np, device="cuda", dtype=torch.float32).requires_grad_(True)
        real_fn = select_kernel("nn.torch_logsumexp_last", x)
        assert real_fn is not None, "Expected nn.torch_logsumexp_last kernel to match width 131073"
        hits = [0]
        def spy_lse(a):
            hits[0] += 1
            return real_fn(a)
        with override_kernel("nn.torch_logsumexp_last", "cuda", spy_lse):
            y = torch.logsumexp(x, dim=-1)
        assert hits[0] == 1, f"Expected online FP32 LSE kernel hit, got hits={hits[0]}"
        y_cpu = y.detach().cpu().numpy()
        ref0 = np.log(np.sum(np.exp(x_np[0].astype(np.float64) - np.max(x_np[0])))) + np.max(x_np[0])
        assert abs(y_cpu[0] - ref0) < 2e-5
        assert np.isnan(y_cpu[1])
        assert np.isposinf(y_cpu[2])
        assert np.isneginf(y_cpu[3])
        assert np.isfinite(y_cpu[4])

        # Determinism + 1st derivative on finite row
        y2 = torch.logsumexp(x, dim=-1)
        assert float((y[0] - y2[0]).abs().item()) == 0.0
        g = torch.autograd.grad(y[0], (x,))[0]
        p0 = np.exp(_ref_log_softmax_np(x_np[0:1])[0])
        assert np.max(np.abs(g[0].detach().cpu().numpy() - p0)) < 2e-5


@pytest.mark.parametrize("dtype,tol_y", [
    (torch.float32, 2e-5),
    (torch.bfloat16, 4e-2),
    (torch.float16, 1e-2),
])
def test_fused_entropy_from_logits_and_no_grad_fusion(dtype, tol_y):
    with jt.flag_scope(use_cuda=1):
        from jittor.backends.cuda.kernels.nn.softmax_cuda import fused_entropy_from_logits

        rng = np.random.default_rng(55)
        x_np = rng.standard_normal((2, 16, 4103)).astype(np.float32)
        x_np[0, 1, :10] = -np.inf  # partial -inf masked logits
        x = torch.tensor(x_np, device="cuda", dtype=dtype)

        xq = x.detach().float().cpu().numpy().astype(np.float64)
        lsm = _ref_log_softmax_np(xq)
        p = np.exp(lsm)
        safe_lsm = np.where(p > 0.0, lsm, 0.0)
        ent_ref = -np.sum(p * safe_lsm, axis=-1)

        with torch.no_grad():
            # Explicit safe entropy treats 0 * -inf == 0.
            ent = fused_entropy_from_logits(x, keepdim=False, sign=1.0)
            assert ent.shape == (2, 16) and ent.dtype == dtype and ent.device.type == "cuda"
            assert np.max(np.abs(ent.float().cpu().numpy() - ent_ref)) < tol_y

            # Automatic expression fusion preserves IEEE 0 * -inf == NaN semantics,
            # matching an independently materialized log_softmax expression.
            lp = F.log_softmax(x, dim=-1)
            ent_ng = -(torch.exp(lp) * lp).sum(-1)
            lp_mat = F.log_softmax(x, dim=-1)
            lp_mat.sync()
            ent_mat = -(torch.exp(lp_mat) * lp_mat).sum(-1)
            got_ng = ent_ng.float().cpu().numpy()
            got_mat = ent_mat.float().cpu().numpy()
            assert np.isnan(got_ng[0, 1]) and np.isnan(got_mat[0, 1])
            finite_mask = ~np.isnan(got_mat)
            assert np.max(np.abs(got_ng[finite_mask] - got_mat[finite_mask])) < tol_y


def test_override_kernel_respected_for_softmax():
    with jt.flag_scope(use_cuda=1):
        from jittor._runtime.dispatch import override_kernel

        x = torch.randn(2, 8, device="cuda", dtype=torch.float32)
        called = []
        def custom_sm(a, log=False, zero_all_neg_inf=False, dim=-1):
            called.append((log, dim))
            return a * 0.0 + 42.0
        with override_kernel("nn.softmax", "cuda", custom_sm):
            y = F.softmax(x, dim=-1)
            assert called and float(y[0, 0].item()) == 42.0


def test_selective_log_softmax_autograd_observers_and_hooks():
    """P0-1: retain_grad, register_hook (before/after gather, multi-consumer), and autograd.grad(loss, lp)."""
    with jt.flag_scope(use_cuda=1):
        idx = torch.zeros((4, 1), device="cuda", dtype=torch.long)
        expected_x0 = 2.0 * (1.0 - 1.0 / 8192.0)

        # (a) retain_grad + hook registered BEFORE gather
        x = torch.zeros((4, 8192), device="cuda", requires_grad=True)
        lp = F.log_softmax(x, -1)
        lp.retain_grad()
        calls = []
        lp.register_hook(lambda g: calls.append(g.detach().cpu().numpy().copy()) or g * 2)
        lp.gather(-1, idx).sum().backward()
        assert len(calls) == 1
        assert lp.grad is not None and abs(float(lp.grad[0, 0].item()) - 1.0) < 1e-5
        assert abs(float(x.grad[0, 0].item()) - expected_x0) < 1e-4

        # (b) retain_grad + hook registered AFTER gather
        x2 = torch.zeros((4, 8192), device="cuda", requires_grad=True)
        lp2 = F.log_softmax(x2, -1)
        out2 = lp2.gather(-1, idx)
        lp2.retain_grad()
        calls2 = []
        lp2.register_hook(lambda g: calls2.append(g.detach().cpu().numpy().copy()) or g * 2)
        out2.sum().backward()
        assert len(calls2) == 1
        assert lp2.grad is not None and abs(float(lp2.grad[0, 0].item()) - 1.0) < 1e-5
        assert abs(float(x2.grad[0, 0].item()) - expected_x0) < 1e-4

        # (c) explicit torch.autograd.grad(loss, lp, allow_unused=True)
        x3 = torch.zeros((4, 8192), device="cuda", requires_grad=True)
        lp3 = F.log_softmax(x3, -1)
        out3 = lp3.gather(-1, idx)
        glp = torch.autograd.grad(out3.sum(), lp3, allow_unused=True)[0]
        assert glp is not None
        assert abs(float(glp[0, 0].item()) - 1.0) < 1e-5
        assert abs(float(glp[0, 1].item())) < 1e-6

        # (d) multi-consumer hook receives combined gather + other consumer gradients
        x4 = torch.zeros((4, 8192), device="cuda", requires_grad=True)
        lp4 = F.log_softmax(x4, -1)
        out4 = lp4.gather(-1, idx)
        calls4 = []
        lp4.register_hook(lambda g: calls4.append(g.detach().cpu().numpy().copy()) or g * 2)
        (out4.sum() + lp4[:, :4].sum()).backward()
        assert len(calls4) == 1
        assert abs(float(calls4[0][0, 0]) - 2.0) < 1e-5
        assert abs(float(calls4[0][0, 1]) - 1.0) < 1e-5


def test_selective_log_softmax_no_grad_boundaries():
    """P0-2: no_grad transitions in both directions preserve requires_grad contract."""
    with jt.flag_scope(use_cuda=1):
        x = torch.zeros((4, 8192), device="cuda", requires_grad=True)
        idx = torch.zeros((4, 1), device="cuda", dtype=torch.long)
        with torch.no_grad():
            lp_ng = F.log_softmax(x, -1)
        out_from_ng = lp_ng.gather(-1, idx)
        assert not lp_ng.requires_grad
        assert not out_from_ng.requires_grad

        lp_g = F.log_softmax(x, -1)
        with torch.no_grad():
            out_in_ng = lp_g.gather(-1, idx)
        assert lp_g.requires_grad
        assert not out_in_ng.requires_grad


def test_auto_entropy_fusion_rejects_lossy_cast():
    """P0-3: lossy casts like lp.int().float() must not be fused into entropy."""
    with jt.flag_scope(use_cuda=1):
        with torch.no_grad():
            x = torch.randn((2, 8192), device="cuda", dtype=torch.float32)
            lp_f = F.log_softmax(x, -1)
            got_f = (lp_f.exp() * lp_f.int().float()).sum(-1)
            lp_m = F.log_softmax(x, -1)
            lp_m.sync()
            got_m = (lp_m.exp() * lp_m.int().float()).sum(-1)
            assert float((got_f - got_m).abs().max().item()) < 1e-4


@pytest.mark.parametrize("idx_dtype", ["int32", "int64"])
@pytest.mark.parametrize("bad_val", [-1, 8192])
def test_selective_log_softmax_multi_index_oob_raises(idx_dtype, bad_val):
    """P1-1: multi-index selective gather rejects negative and upper-bound indices."""
    from _helpers.child_process import run_python_child
    code = f"""
import sys, torch, torch.nn.functional as F, jittor as jt
with jt.flag_scope(use_cuda=1), torch.no_grad():
    x = torch.zeros((2, 8192), device="cuda", dtype=torch.float32)
    idx = torch.tensor([[0, {bad_val}, 1, 2], [0, 1, 2, 3]], device="cuda", dtype=torch.{idx_dtype})
    lp = F.log_softmax(x, -1)
    try:
        _ = lp.gather(-1, idx).numpy()
    except (IndexError, jt.JittorIndexError):
        sys.exit(0)
    sys.exit(2)
"""
    proc = run_python_child(["-c", code.strip()], env={"JITTOR_TORCH_SHIM": "1"}, timeout=120)
    assert proc.returncode == 0, f"Expected JittorIndexError rc=0, got rc={proc.returncode}\nstderr={proc.stderr[-500:]}"


def test_selective_log_softmax_unit_slice_autograd_and_late_hook():
    """P0-A: unit-leading slice unwrapping preserves autograd.grad(loss, row) and late row hooks."""
    with jt.flag_scope(use_cuda=1):
        x = torch.zeros((1, 4, 8192), device="cuda", requires_grad=True)
        row = x[0]
        idx = torch.zeros((4, 1), device="cuda", dtype=torch.long)
        lp = F.log_softmax(row, -1)
        out = lp.gather(-1, idx)
        g_row = torch.autograd.grad(out.sum(), row, allow_unused=True)[0]
        assert g_row is not None
        assert abs(float(g_row[0, 0].item()) - (1.0 - 1.0 / 8192)) < 1e-4

        x2 = torch.zeros((1, 4, 8192), device="cuda", requires_grad=True)
        row2 = x2[0]
        lp2 = F.log_softmax(row2, -1)
        out2 = lp2.gather(-1, idx)
        hits = [0]
        def dbl(g):
            hits[0] += 1
            return g * 2.0
        row2.register_hook(dbl)
        out2.sum().backward()
        assert hits[0] == 1
        assert abs(float(x2.grad[0, 0, 0].item()) - 2.0 * (1.0 - 1.0 / 8192)) < 1e-4


@pytest.mark.parametrize("mode", ["contiguous", "view_alias", "noncontig_view", "retained_lp"])
def test_selective_log_softmax_mutated_index_raises_inplace_error(mode):
    """P0-B: mutating gather indices (contiguous, views, aliases, retained lp) raises inplace error."""
    with jt.flag_scope(use_cuda=1):
        x = torch.zeros((4, 8192), device="cuda", requires_grad=True)
        if mode == "view_alias":
            raw = torch.zeros((4, 2), device="cuda", dtype=torch.long)
            raw.sync()
            idx = raw[:, :1]
        elif mode == "noncontig_view":
            raw = torch.zeros((2, 4), device="cuda", dtype=torch.long)
            raw.sync()
            idx = raw[:1, :].transpose(0, 1)
        else:
            idx = torch.zeros((4, 1), device="cuda", dtype=torch.long)
            idx.sync()
        lp = F.log_softmax(x, -1)
        if mode == "retained_lp":
            lp.retain_grad()
        out = lp.gather(-1, idx)
        out.sync()
        if mode in ("view_alias", "noncontig_view"):
            raw.fill_(2)
        else:
            idx.fill_(2)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            out.sum().backward()


@pytest.mark.parametrize("dtype,expected", [
    (torch.bfloat16, -9.098758),
    (torch.float16, -9.035789),
])
def test_auto_entropy_fusion_rejects_widening_casts(dtype, expected):
    """P0-D: widened FP16/BF16 log_softmax().float() entropy preserves low-precision rounding."""
    with jt.flag_scope(use_cuda=1), torch.no_grad():
        x = torch.zeros((4, 8192), dtype=dtype, device="cuda")
        lp = F.log_softmax(x, -1).float()
        res = (lp.exp() * lp).sum(-1)
        assert abs(float(res[0].item()) - expected) < 1e-4


def test_explicit_safe_entropy_grad_enabled_neg_inf_parity():
    """P1-A: explicit fused_entropy_from_logits(ieee_neg_inf=False) is finite in forward & backward."""
    import math
    from jittor.backends.cuda.kernels.nn.softmax_cuda import fused_entropy_from_logits
    with jt.flag_scope(use_cuda=1):
        x_ng = torch.zeros((1, 8192), dtype=torch.float32, device="cuda")
        x_ng[0, 0] = float("-inf")
        with torch.no_grad():
            h_ng = float(fused_entropy_from_logits(x_ng, ieee_neg_inf=False)[0].item())
        x_g = torch.zeros((1, 8192), dtype=torch.float32, device="cuda", requires_grad=True)
        with torch.no_grad():
            x_g[0, 0] = float("-inf")
        h_g = fused_entropy_from_logits(x_g, ieee_neg_inf=False)
        assert math.isfinite(float(h_g[0].item()))
        assert abs(float(h_g[0].item()) - h_ng) < 1e-4
        g = torch.autograd.grad(h_g.sum(), x_g)[0]
        assert bool(torch.isfinite(g).all().item())
        assert float(g[0, 0].item()) == 0.0


def test_selective_log_softmax_collected_hooked_slice_and_finished_reshape():
    """P0-A: collected hooked wrapper and finished reshape(slice) preserve autograd observers."""
    import gc
    with jt.flag_scope(use_cuda=1):
        # Case 1: hooked Python wrapper collected before gather
        x = torch.zeros((1, 4, 8192), device="cuda", requires_grad=True)
        idx = torch.zeros((4, 1), device="cuda", dtype=torch.long)
        row = x[0]
        hits = []
        row.register_hook(lambda g: hits.append(1) or g * 2.0)
        lp = F.log_softmax(row, -1)
        del row
        gc.collect()
        lp.gather(-1, idx).sum().backward()
        assert len(hits) == 1
        assert abs(float(x.grad[0, 0, 0].item()) - 2.0 * (1.0 - 1.0 / 8192)) < 1e-4

        # Case 2: finished reshape of a unit-leading slice
        x2 = torch.zeros((1, 4, 8192), device="cuda", requires_grad=True)
        row2 = x2[0]
        src2 = row2.reshape(4, 8192)
        src2.sync()
        lp2 = F.log_softmax(src2, -1)
        out2 = lp2.gather(-1, idx)
        g_row2 = torch.autograd.grad(out2.sum(), row2, allow_unused=True)[0]
        assert g_row2 is not None
        assert abs(float(g_row2[0, 0].item()) - (1.0 - 1.0 / 8192)) < 1e-4

        x3 = torch.zeros((1, 4, 8192), device="cuda", requires_grad=True)
        row3 = x3[0]
        src3 = row3.reshape(4, 8192)
        src3.sync()
        lp3 = F.log_softmax(src3, -1)
        out3 = lp3.gather(-1, idx)
        hits3 = []
        row3.register_hook(lambda g: hits3.append(1) or g * 2.0)
        out3.sum().backward()
        assert len(hits3) == 1
        assert abs(float(x3.grad[0, 0, 0].item()) - 2.0 * (1.0 - 1.0 / 8192)) < 1e-4

        # Case 3: hooked 2D slice under create_graph=True and retain_graph=True double-backward
        x4 = torch.zeros((1, 4, 8192), device="cuda", requires_grad=True)
        row4 = x4[0]
        hits4 = []
        row4.register_hook(lambda g: hits4.append(1) or g * 2.0)
        out4 = F.log_softmax(row4, -1).gather(-1, idx)
        g4 = torch.autograd.grad(out4.sum(), x4, create_graph=True)[0]
        assert len(hits4) == 1
        assert abs(float(g4[0, 0, 0].item()) - 2.0 * (1.0 - 1.0 / 8192)) < 1e-4

        x5 = torch.zeros((1, 4, 8192), device="cuda", requires_grad=True)
        out5 = F.log_softmax(x5[0], -1).gather(-1, idx)
        out5.sum().backward(retain_graph=True)
        out5.sum().backward()
        assert abs(float(x5.grad[0, 0, 0].item()) - 2.0 * (1.0 - 1.0 / 8192)) < 1e-4


@pytest.mark.parametrize("dtype,tol", [
    (torch.float32, 1e-4),
    (torch.float16, 1e-2),
    (torch.bfloat16, 2e-2),
])
def test_explicit_safe_entropy_low_precision_grad_parity(dtype, tol):
    """P1-G: explicit fused_entropy_from_logits matches FP64 reference and no-grad dtype across FP32/FP16/BF16."""
    import math
    from jittor.backends.cuda.kernels.nn.softmax_cuda import fused_entropy_from_logits
    ref_h = math.log(8191.0)
    with jt.flag_scope(use_cuda=1):
        x_ng = torch.zeros((1, 8192), dtype=dtype, device="cuda")
        x_ng[0, 0] = float("-inf")
        with torch.no_grad():
            h_ng = fused_entropy_from_logits(x_ng, ieee_neg_inf=False)
        x_g = torch.zeros((1, 8192), dtype=dtype, device="cuda", requires_grad=True)
        with torch.no_grad():
            x_g[0, 0] = float("-inf")
        h_g = fused_entropy_from_logits(x_g, ieee_neg_inf=False)
        assert h_g.dtype == dtype and h_ng.dtype == dtype
        assert abs(float(h_g[0].item()) - ref_h) < tol
        assert abs(float(h_g[0].item()) - float(h_ng[0].item())) <= tol
        g = torch.autograd.grad(h_g.sum(), x_g)[0]
        assert bool(torch.isfinite(g).all().item())
        assert float(g[0, 0].item()) == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_selective_log_softmax_native_grad_targets(dtype):
    """P0-J: native jt.grad(loss, lp), jt.grad(loss, [lp, x]), and multi-consumer jt.grad(loss, lp)."""
    with jt.flag_scope(use_cuda=1):
        x = torch.zeros((4, 8192), device="cuda", dtype=dtype, requires_grad=True)
        idx = torch.zeros((4, 1), device="cuda", dtype=torch.long)

        # Single-target jt.grad(loss, lp)
        lp1 = F.log_softmax(x, -1)
        g_lp1 = jt.grad(lp1.gather(-1, idx).sum(), lp1)
        assert float(g_lp1[0, 0].item()) == 1.0
        assert float(g_lp1[0, 1].item()) == 0.0

        # Simultaneous-target jt.grad(loss, [lp, x])
        lp2 = F.log_softmax(x, -1)
        g_lp2, g_x2 = jt.grad(lp2.gather(-1, idx).sum(), [lp2, x])
        assert float(g_lp2[0, 0].item()) == 1.0
        assert float(g_lp2[0, 1].item()) == 0.0
        assert abs(float(g_x2[0, 0].item()) - (1.0 - 1.0 / 8192)) < 2e-2

        # Multi-consumer jt.grad(loss, lp): gather + direct slice consumer must both contribute
        lp3 = F.log_softmax(x, -1)
        loss3 = lp3.gather(-1, idx).sum() + lp3[:, :2].sum()
        g_lp3 = jt.grad(loss3, lp3)
        assert float(g_lp3[0, 0].item()) == 2.0
        assert float(g_lp3[0, 1].item()) == 1.0
        assert float(g_lp3[0, 2].item()) == 0.0


# ---------------------------------------------------------------------------
# New PR-5 Regression Tests (M-P1-2, M-P1-6, M-PERF-2, and #87 verl entropy)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("create_graph", [False, True])
def test_log_softmax_gather_peaked_bf16(create_graph):
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        logits = np.full((1, 4103), -100., dtype=np.float32)
        logits[0, :2] = (0., -7.)
        x = torch.tensor(logits, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        idx = torch.zeros((1, 1), device="cuda", dtype=torch.long)
        y = F.log_softmax(x, dim=-1).gather(-1, idx)
        grad, = torch.autograd.grad(y.sum() * 1024., x, create_graph=create_graph)
        assert grad.is_cuda and grad.dtype == x.dtype
        # 1024 * (1 - 1 / (1 + exp(-7))) rounded once to BF16.
        assert grad[0, 0].float().item() == 0.93359375


@pytest.mark.parametrize("create_graph", [False, True])
@pytest.mark.parametrize("dtype,offset", [
    (torch.float32, float("inf")),
    (torch.float32, 1e9),
    (torch.bfloat16, 4096.),
])
def test_strided_logsumexp_output_based_grad(create_graph, dtype, offset):
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        logits = np.zeros((2, 4, 4103), dtype=np.float32)
        if np.isinf(offset):
            logits[..., 0] = offset
        else:
            logits.fill(offset)
        base = torch.tensor(logits, device="cuda", dtype=dtype, requires_grad=True)
        x = base[:, 1:3, :]
        assert not x.is_contiguous()
        y = torch.logsumexp(x, dim=-1)
        grad, = torch.autograd.grad(y.sum(), x, create_graph=create_graph)
        assert grad.is_cuda and grad.dtype == dtype
        if create_graph:
            assert grad.requires_grad
        np.testing.assert_array_equal(y.detach().float().cpu().numpy(), offset)
        # Torch differentiates exp(x - returned_lse), including inf - inf.
        expected = np.ones((2, 2, 4103), dtype=np.float32)
        if np.isinf(offset):
            expected.fill(0.)
            expected[..., 0] = np.nan
        np.testing.assert_array_equal(grad.detach().float().cpu().numpy(), expected)


@pytest.mark.parametrize("dtype,tol1,tol2", [
    (torch.float32, 2e-5, 5e-5),
    (torch.bfloat16, 4e-2, 6e-2),
])
def test_log_softmax_gather_create_graph_second_order_parity(dtype, tol1, tol2):
    """M-P1-2: create_graph=True preserves exact 2nd-order gradients even with constant grad_out."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(2026)
        B, S, V = 2, 6, 4103
        x_np = rng.standard_normal((B, S, V)).astype(np.float32) * 0.5
        idx_np = rng.integers(0, V, (B, S, 1))
        w_np = (rng.standard_normal((B, S, 1)) + 0.5).astype(np.float32)
        v_np = rng.standard_normal((B, S, V)).astype(np.float32)

        # Case A: constant grad_out (out.sum() -> grad_out.requires_grad == False)
        x = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        idx = torch.tensor(idx_np, device="cuda", dtype=torch.long)
        v = torch.tensor(v_np, device="cuda", dtype=dtype)
        out = F.log_softmax(x, dim=-1).gather(dim=-1, index=idx)
        g1 = torch.autograd.grad(out.sum(), x, create_graph=True)[0]
        assert g1.requires_grad
        g2 = torch.autograd.grad((g1 * v).sum(), x)[0]

        # Compare against explicitly materialized unfused reference
        x_ref = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
        lp_ref = F.log_softmax(x_ref, dim=-1)
        lp_ref.sync()
        out_ref = lp_ref.gather(dim=-1, index=idx)
        g1_ref = torch.autograd.grad(out_ref.sum(), x_ref, create_graph=True)[0]
        g2_ref = torch.autograd.grad((g1_ref * v).sum(), x_ref)[0]

        assert float((g1.float() - g1_ref.float()).abs().max().item()) < tol1
        assert float((g2.float() - g2_ref.float()).abs().max().item()) < tol2

        # Analytical FP64 Hessian-vector product check for Case A:
        # g1 = onehot(idx) - p  =>  d(sum(g1 * v))/dx = -p * (v - sum(p * v))
        xq = x.detach().float().cpu().numpy().astype(np.float64)
        vq = v.detach().float().cpu().numpy().astype(np.float64)
        p64 = np.exp(_ref_log_softmax_np(xq))
        hvp64 = -p64 * (vq - np.sum(p64 * vq, axis=-1, keepdims=True))
        assert np.max(np.abs(g2.detach().float().cpu().numpy() - hvp64)) < tol2

        # Case B: non-constant grad_out ((out * w).sum()) -> mixed partial w.r.t. w & x
        if dtype == torch.float32:
            xb = torch.tensor(x_np, device="cuda", dtype=dtype, requires_grad=True)
            wb = torch.tensor(w_np, device="cuda", dtype=dtype, requires_grad=True)
            outb = F.log_softmax(xb, dim=-1).gather(dim=-1, index=idx)
            g1b = torch.autograd.grad((outb * wb).sum(), xb, create_graph=True)[0]
            assert g1b.requires_grad
            g2_x, g2_w = torch.autograd.grad((g1b * v).sum(), (xb, wb))

            # d(sum(g1b * v))/dw = sum((onehot(idx) - p) * v, dim=-1)
            g2_w_ref = np.take_along_axis(vq, idx_np, axis=-1) - np.sum(p64 * vq, axis=-1, keepdims=True)
            g2_x_ref = -w_np.astype(np.float64) * p64 * (vq - np.sum(p64 * vq, axis=-1, keepdims=True))
            assert np.max(np.abs(g2_w.detach().cpu().numpy() - g2_w_ref)) < tol2
            assert np.max(np.abs(g2_x.detach().cpu().numpy() - g2_x_ref)) < tol2


def test_auto_entropy_fusion_extreme_finite_fp16_bf16_fp32_nan_parity():
    """M-P1-6: auto entropy fusion preserves IEEE 0 * -inf = NaN on extreme finite FP16/BF16/FP32 logits."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        # FP16 cases: max finite is 65504; midpoint to inf is 65520.
        fp16_cases = [
            # (row0_first, row0_second, expect_nan)
            (65504.0, -65504.0, True),   # lp_min = -131008 -> -inf in fp16 -> 0 * -inf = NaN
            (100.0, -65504.0, True),     # lp_min = -65604 -> -inf in fp16 -> NaN
            (65504.0, 65504.0, False),   # lp_min = -log(C) -> finite -> log(C)
            (0.0, -65504.0, True),       # with C=4103, log_s ~ 8.32 -> -65512.32 rounds to -65504? Wait check vs mat!
        ]
        for a, b, _ in fp16_cases:
            raw = torch.full((2, 4103), a, device="cuda", dtype=torch.float16)
            raw[0, 1] = b
            lp_f = F.log_softmax(raw, dim=-1)
            ent_f = -(torch.exp(lp_f) * lp_f).sum(-1)
            lp_m = F.log_softmax(raw, dim=-1)
            lp_m.sync()
            ent_m = -(torch.exp(lp_m) * lp_m).sum(-1)
            got_f = ent_f.float().cpu().numpy()
            got_m = ent_m.float().cpu().numpy()
            np.testing.assert_array_equal(np.isnan(got_f), np.isnan(got_m))
            fin = ~np.isnan(got_m)
            if np.any(fin):
                assert np.max(np.abs(got_f[fin] - got_m[fin])) < 2e-2

        # Explicit sanity: [65504, -65504] MUST be NaN in FP16
        x_ext = torch.tensor([[65504.0, -65504.0], [65504.0, 65504.0]], device="cuda", dtype=torch.float16)
        lp_ext = F.log_softmax(x_ext, dim=-1)
        ent_ext = -(torch.exp(lp_ext) * lp_ext).sum(-1)
        assert bool(torch.isnan(ent_ext[0]).item())
        assert bool(torch.isfinite(ent_ext[1]).item())

        # Extreme finite FP32 and BF16 where (min_x - max_x) overflows FP32 to -inf
        for dt in (torch.float32, torch.bfloat16):
            xe = torch.tensor([[3.0e38, -3.0e38], [1.0, 2.0]], device="cuda", dtype=dt)
            lp_e = F.log_softmax(xe, dim=-1)
            ent_e = -(torch.exp(lp_e) * lp_e).sum(-1)
            assert bool(torch.isnan(ent_e[0]).item())
            assert bool(torch.isfinite(ent_e[1]).item())


def test_override_kernel_respected_before_during_after_fast_softmax():
    """M-PERF-2: generation-cached F.softmax fast path honors overrides before/during/after and None overrides."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        from jittor._runtime.dispatch import override_kernel

        x = torch.randn(2, 16, 4096, device="cuda", dtype=torch.bfloat16)
        y_base = F.softmax(x, dim=-1)
        seen = []

        def custom_sm(a, log=False, zero_all_neg_inf=False, dim=-1):
            seen.append((log, dim))
            return jt.full(a.shape, 0.25, dtype=a.dtype)

        with override_kernel("nn.softmax", "cuda", custom_sm):
            y_ov = F.softmax(x, dim=-1)
            assert len(seen) == 1
            assert float(y_ov[0, 0, 0].float().item()) == 0.25

        # Restored fast path matches baseline
        y_after = F.softmax(x, dim=-1)
        assert float((y_after.float() - y_base.float()).abs().max().item()) == 0.0

        # None override falls back cleanly without raising
        with override_kernel("nn.softmax", "cuda", None):
            y_none = F.softmax(x, dim=-1)
            assert float((y_none.float() - y_base.float()).abs().max().item()) < 2e-2


def _verl_entropy_from_logits(logits):
    """Exact unmodified verl 0.9.1 entropy_from_logits formula."""
    pd = F.softmax(logits, dim=-1)
    return torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)


@pytest.mark.parametrize("dtype,tol_y,tol_g", [
    (torch.float32, 3e-5, 3e-5),
    (torch.bfloat16, 5e-2, 4e-2),
    (torch.float16, 2e-2, 1e-2),
])
@pytest.mark.parametrize("strided", [False, True])
def test_verl_strided_entropy_from_logits_fwd_bwd_parity(dtype, tol_y, tol_g, strided):
    """#87: generic strided-3D last-dim-contiguous verl entropy_from_logits (logsumexp - sum(softmax*x)) fwd+bwd."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(777 + (1 if strided else 0))
        B, S, V = 2, 12, 4103  # unaligned vocab > 4096
        raw_np = rng.standard_normal((B, S, V)).astype(np.float32) * 0.7
        w_np = (rng.standard_normal((B, 6 if strided else S)) + 0.5).astype(np.float32)

        base = torch.tensor(raw_np, device="cuda", dtype=dtype, requires_grad=True)
        w = torch.tensor(w_np, device="cuda", dtype=torch.float32)
        jt.sync_all(True)

        logits = base[:, 3:9, :] if strided else base
        if strided:
            assert not logits._storage_is_contiguous()

        fb0 = _fallback_count()
        ent = _verl_entropy_from_logits(logits)
        assert ent.device.type == "cuda" and ent.dtype == dtype and ent.requires_grad
        g_base = torch.autograd.grad((ent.float() * w).sum(), (base,))[0]
        assert g_base.device.type == "cuda" and g_base.dtype == dtype
        jt.sync_all(True)
        assert _fallback_count() == fb0

        # Exact FP64 analytical reference on quantized values
        xq = logits.detach().float().cpu().numpy().astype(np.float64)
        lsm = _ref_log_softmax_np(xq)
        p = np.exp(lsm)
        ent_ref = -np.sum(p * lsm, axis=-1)
        g_slice_ref = -w_np.astype(np.float64)[..., None] * p * (lsm + ent_ref[..., None])
        g_base_ref = np.zeros_like(raw_np, dtype=np.float64)
        if strided:
            g_base_ref[:, 3:9, :] = g_slice_ref
        else:
            g_base_ref = g_slice_ref

        assert np.max(np.abs(ent.detach().float().cpu().numpy() - ent_ref)) < tol_y
        assert np.max(np.abs(g_base.detach().float().cpu().numpy() - g_base_ref)) < tol_g

        # Also test unfinished strided slice (direct linear output sliced before sync!)
        if strided:
            h = torch.tensor(rng.standard_normal((B, S, 16)).astype(np.float32) * 0.2,
                             device="cuda", dtype=dtype, requires_grad=True)
            weight = torch.tensor(rng.standard_normal((V, 16)).astype(np.float32) * 0.2,
                                  device="cuda", dtype=dtype, requires_grad=True)
            jt.sync_all(True)
            lin = F.linear(h, weight)
            resp = lin[:, 3:9, :]
            ent_u = _verl_entropy_from_logits(resp)
            gh_u = torch.autograd.grad((ent_u.float() * w).sum(), (h,))[0]
            # Compare against synced contiguous reference
            h2 = h.detach().clone().requires_grad_(True)
            lin2 = F.linear(h2, weight.detach())
            resp2 = lin2[:, 3:9, :].contiguous()
            resp2.sync()
            pd2 = F.softmax(resp2, dim=-1)
            pd2.sync()
            ent2 = torch.logsumexp(resp2, dim=-1) - torch.sum(pd2 * resp2, dim=-1)
            gh2 = torch.autograd.grad((ent2.float() * w).sum(), (h2,))[0]
            assert float((ent_u.float() - ent2.float()).abs().max().item()) < tol_y
            assert float((gh_u.float() - gh2.float()).abs().max().item()) < tol_g

            # Cross-check CUDA strided verl entropy (> 4096 fused matcher) against Jittor CPU execution
            if dtype == torch.float32:
                import jittor.backends.cuda.kernels.nn.softmax_cuda as _sm_cu
                xc_np = rng.standard_normal((2, 6, 4103)).astype(np.float32) * 0.7
                wc_np = (rng.standard_normal((2, 3)) + 0.5).astype(np.float32)
                b_cu = torch.tensor(xc_np, device="cuda", dtype=torch.float32, requires_grad=True)
                orig_dot_exec = _sm_cu._FusedStridedSoftmaxDot.execute
                dot_hits = [0]
                def _spy_dot(self_fn, *args, **kwargs):
                    dot_hits[0] += 1
                    return orig_dot_exec(self_fn, *args, **kwargs)
                _sm_cu._FusedStridedSoftmaxDot.execute = _spy_dot
                try:
                    e_cu = _verl_entropy_from_logits(b_cu[:, 1:4, :])
                finally:
                    _sm_cu._FusedStridedSoftmaxDot.execute = orig_dot_exec
                assert dot_hits[0] == 1, f"expected fused _FusedStridedSoftmaxDot at width=4103, got {dot_hits[0]}"
                g_cu = torch.autograd.grad((e_cu * torch.tensor(wc_np, device="cuda")).sum(), (b_cu,))[0]
                with jt.flag_scope(use_cuda=0):
                    b_cp = torch.tensor(xc_np, device="cpu", dtype=torch.float32, requires_grad=True)
                    e_cp = _verl_entropy_from_logits(b_cp[:, 1:4, :])
                    g_cp = torch.autograd.grad((e_cp * torch.tensor(wc_np, device="cpu")).sum(), (b_cp,))[0]
                    np.testing.assert_allclose(e_cu.detach().cpu().numpy(), e_cp.detach().numpy(), rtol=3e-5, atol=3e-5)
                    np.testing.assert_allclose(g_cu.detach().cpu().numpy(), g_cp.detach().numpy(), rtol=3e-5, atol=3e-5)

        # Also test no_grad mode
        with torch.no_grad():
            logits_ng = base.detach()[:, 3:9, :] if strided else base.detach()
            ent_ng = _verl_entropy_from_logits(logits_ng)
            assert not ent_ng.requires_grad
            assert np.max(np.abs(ent_ng.float().cpu().numpy() - ent_ref)) < tol_y


def test_verl_strided_entropy_edge_cases_observers_create_graph_and_inplace():
    """Verify special values, pd observers, create_graph=True, and inplace version checks on strided verl entropy."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        # 1. Special values: NaN, +inf, partial -inf, all -inf, extreme finite FP16
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            raw = torch.zeros((2, 6, 4103), device="cuda", dtype=dt)
            raw[0, 1, 5] = float("nan")
            raw[0, 2, 7] = float("inf")
            raw[0, 3, 9] = float("-inf")
            raw[0, 4, :] = float("-inf")
            if dt == torch.float16:
                raw[0, 5, 0] = 65504.0
                raw[0, 5, 1] = -65504.0
            jt.sync_all(True)
            with torch.no_grad():
                sl = raw[:, 1:6, :]
                lse = torch.logsumexp(sl, dim=-1)
                ent = _verl_entropy_from_logits(sl)
                assert bool(torch.isnan(lse[0, 0]).item())
                assert bool(torch.isposinf(lse[0, 1]).item())
                assert bool(torch.isfinite(lse[0, 2]).item())
                assert bool(torch.isneginf(lse[0, 3]).item())
                # All four non-finite rows yield NaN for sum(softmax(x) * x) and entropy
                assert bool(torch.isnan(ent[0, 0]).item())
                assert bool(torch.isnan(ent[0, 1]).item())
                assert bool(torch.isnan(ent[0, 2]).item())
                assert bool(torch.isnan(ent[0, 3]).item())
                if dt == torch.float16:
                    # softmax([65504, -65504]) = [1, 0], pd * x = [65504, -0], finite!
                    assert bool(torch.isfinite(lse[0, 4]).item())
                    assert bool(torch.isfinite(ent[0, 4]).item())

        # 2. pd observer (retain_grad + register_hook) must NOT be bypassed
        rng = np.random.default_rng(321)
        x_np = rng.standard_normal((2, 6, 4103)).astype(np.float32) * 0.5
        base = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
        jt.sync_all(True)
        sl = base[:, 1:5, :]
        pd = F.softmax(sl, dim=-1)
        ent = torch.logsumexp(sl, dim=-1) - torch.sum(pd * sl, dim=-1)
        pd.retain_grad()
        hits = []
        pd.register_hook(lambda g: hits.append(1) or g * 2.0)
        ent.sum().backward()
        assert len(hits) == 1
        assert pd.grad is not None and pd.grad.shape == sl.shape

        # Compare against unfused reference with same hook
        base2 = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
        jt.sync_all(True)
        sl2 = base2[:, 1:5, :]
        pd2 = F.softmax(sl2, dim=-1)
        pd2.sync()
        pd2.retain_grad()
        pd2.register_hook(lambda g: g * 2.0)
        ent2 = torch.logsumexp(sl2, dim=-1) - torch.sum(pd2 * sl2, dim=-1)
        ent2.sum().backward()
        assert float((base.grad - base2.grad).abs().max().item()) < 5e-5
        assert float((pd.grad - pd2.grad).abs().max().item()) < 5e-5

        # 3. create_graph=True 2nd-order gradient parity on verl entropy_from_logits
        base3 = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
        jt.sync_all(True)
        sl3 = base3[:, 1:5, :]
        v = torch.tensor(rng.standard_normal(x_np.shape).astype(np.float32), device="cuda", dtype=torch.float32)
        ent3 = _verl_entropy_from_logits(sl3)
        g1 = torch.autograd.grad(ent3.sum(), base3, create_graph=True)[0]
        assert g1.requires_grad
        g2 = torch.autograd.grad((g1 * v).sum(), base3)[0]

        base4 = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
        jt.sync_all(True)
        sl4 = base4[:, 1:5, :].contiguous()
        pd4 = F.softmax(sl4, dim=-1)
        pd4.sync()
        ent4 = torch.logsumexp(sl4, dim=-1) - torch.sum(pd4 * sl4, dim=-1)
        g1_ref = torch.autograd.grad(ent4.sum(), base4, create_graph=True)[0]
        g2_ref = torch.autograd.grad((g1_ref * v).sum(), base4)[0]
        assert float((g1 - g1_ref).abs().max().item()) < 5e-5
        assert float((g2 - g2_ref).abs().max().item()) < 1e-4

        # 3b. Mixed grad requirements: no_grad softmax * requires_grad logits (and vice versa)
        bm = torch.randn((2, 8, 4103), device="cuda", dtype=torch.float32, requires_grad=True)
        slm = bm[:, 2:6, :]
        with torch.no_grad():
            pd_const = F.softmax(slm, dim=-1)
        dot_const_pd = torch.sum(pd_const * slm, dim=-1)
        g_const_pd = torch.autograd.grad(dot_const_pd.sum(), (bm,))[0]
        bm_ref = bm.detach().clone().requires_grad_(True)
        slm_ref = bm_ref[:, 2:6, :]
        with torch.no_grad():
            pd_ref = F.softmax(slm_ref.float(), dim=-1).clone()
        g_ref_const = torch.autograd.grad((pd_ref * slm_ref).sum(), (bm_ref,))[0]
        np.testing.assert_allclose(g_const_pd.cpu().numpy(), g_ref_const.cpu().numpy(), atol=1e-5, rtol=1e-5)

        bm2 = torch.randn((2, 8, 4103), device="cuda", dtype=torch.float32, requires_grad=True)
        slm2 = bm2[:, 2:6, :]
        pd_grad_only = F.softmax(slm2, dim=-1)
        dot_const_x = torch.sum(pd_grad_only * slm2.detach(), dim=-1)
        g_const_x = torch.autograd.grad(dot_const_x.sum(), (bm2,))[0]
        p_np = pd_grad_only.detach().cpu().numpy()
        x_np2 = slm2.detach().cpu().numpy()
        want_gx = np.zeros((2, 8, 4103), dtype=np.float32)
        want_gx[:, 2:6, :] = p_np * (x_np2 - np.sum(p_np * x_np2, axis=-1, keepdims=True))
        np.testing.assert_allclose(g_const_x.cpu().numpy(), want_gx, atol=2e-5, rtol=2e-5)

        # 4. In-place mutation on base logits raises RuntimeError during backward
        base5 = torch.tensor(x_np, device="cuda", dtype=torch.float32, requires_grad=True)
        jt.sync_all(True)
        sl5 = base5[:, 1:5, :]
        ent5 = _verl_entropy_from_logits(sl5)
        ent5.sync()
        with torch.no_grad():
            base5.add_(1.0)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            ent5.sum().backward()


def test_verl_strided_entropy_zero_vocab_intermediate_vram():
    """#87 VRAM proof: strided 3D (4, 384, 151936) BF16 verl entropy allocates ~0 MiB vocab intermediates in no_grad."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        B, S, V = 4, 512, 151936
        # Full logits buffer is 4 * 512 * 151936 * 2 = 593.5 MiB; 384-token slice is 445.1 MiB.
        logits = torch.zeros((B, S, V), device="cuda", dtype=torch.bfloat16)
        jt.sync_all(True)
        jt.gc()
        base_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()

        resp_logits = logits[:, 127:511, :]
        assert not resp_logits._storage_is_contiguous()
        ent = _verl_entropy_from_logits(resp_logits)
        jt.sync_all(True)
        peak_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        delta_mb = peak_mb - base_mb
        # Without fusion, softmax(resp_logits) + contiguous(resp_logits) allocates >= 890 MiB.
        # With fusion, only (4, 384) outputs (~3 KB) are allocated!
        assert delta_mb < 32.0, f"Unexpected strided verl entropy VRAM delta: {delta_mb:.1f} MiB (base={base_mb:.1f}, peak={peak_mb:.1f})"
        del ent, resp_logits, logits


def test_rlhf_vocab_losses_cuda_graph_step_capture_and_replay():
    """Verify strided verl entropy & log_softmax().gather(K=1,4) capture and replay with varying logits & indices."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"), torch.no_grad():
        B, S, V = 2, 5, 4103
        rng = np.random.default_rng(777)
        base_np = rng.standard_normal((B, S, V)).astype(np.float32)
        full = torch.tensor(base_np, device="cuda", dtype=torch.bfloat16)
        idx1 = torch.zeros((B, S, 1), dtype=torch.int64, device="cuda")
        idx4 = torch.zeros((B, S, 4), dtype=torch.int64, device="cuda")

        @jt.capture_step
        def step_fn(f, i1, i4):
            xs = f[:, :4, :]
            ent = _verl_entropy_from_logits(xs)
            lp = F.log_softmax(f, dim=-1)
            g1 = lp.gather(-1, i1)
            g4 = lp.gather(-1, i4)
            return ent, g1, g4

        fb0 = _fallback_count()
        ent_snaps = []
        g1_snaps = []
        g4_snaps = []
        for k in range(6):
            scale = float(0.5 + 0.25 * k)
            new_np = (base_np * scale + 0.1 * k).astype(np.float32)
            i1_np = rng.integers(0, V, size=(B, S, 1), dtype=np.int64)
            i4_np = rng.integers(0, V, size=(B, S, 4), dtype=np.int64)
            full.copy_(torch.tensor(new_np, device="cuda", dtype=torch.bfloat16))
            idx1.copy_(torch.tensor(i1_np, device="cuda", dtype=torch.int64))
            idx4.copy_(torch.tensor(i4_np, device="cuda", dtype=torch.int64))
            ent_o, g1_o, g4_o = step_fn(full, idx1, idx4)
            jt.sync_all()
            ent_got = ent_o.float().cpu().numpy()
            g1_got = g1_o.float().cpu().numpy()
            g4_got = g4_o.float().cpu().numpy()
            ent_snaps.append(ent_got.copy())
            g1_snaps.append(g1_got.copy())
            g4_snaps.append(g4_got.copy())
            # Exact per-element FP64 references
            x_bf = full.float().cpu().numpy().astype(np.float64)
            lsm_s = _ref_log_softmax_np(x_bf[:, :4, :])
            ent_ref = -np.sum(np.exp(lsm_s) * lsm_s, axis=-1)
            lsm_f = _ref_log_softmax_np(x_bf)
            g1_ref = np.take_along_axis(lsm_f, i1_np, axis=-1)
            g4_ref = np.take_along_axis(lsm_f, i4_np, axis=-1)
            np.testing.assert_allclose(ent_got, ent_ref, rtol=2e-2, atol=6e-2)
            np.testing.assert_allclose(g1_got, g1_ref, rtol=2e-2, atol=5e-2)
            np.testing.assert_allclose(g4_got, g4_ref, rtol=2e-2, atol=5e-2)

        assert _fallback_count() == fb0
        assert step_fn.stats["replayed"] > 0, f"Expected replay, stats={step_fn.stats}"
        assert step_fn.stats["graph"] > 0, (
            f"Expected CUDA Graph capture/replay, stats={step_fn.stats} "
            f"refused={getattr(step_fn, '_graph_refused', None)}"
        )
        # Ensure outputs vary per-element across mutated logits and indices
        assert float(np.max(np.abs(ent_snaps[-1] - ent_snaps[0]))) > 0.5
        assert float(np.max(np.abs(g1_snaps[-1] - g1_snaps[0]))) > 0.5
        assert float(np.max(np.abs(g4_snaps[-1] - g4_snaps[0]))) > 0.5


def test_verl_strided_entropy_special_values_fwd_bwd():
    """Verify NaN / +inf / -inf / all -inf / extreme finite parity in strided verl lse & dot fwd+bwd."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        W = 4097
        for dt, hi in ((torch.float32, 1e37), (torch.float16, 65504.0), (torch.bfloat16, 1e37)):
            pad = torch.zeros((2, 4, W), dtype=dt, device="cuda")
            pad[0, 0, 1] = float("inf")        # [0, +inf, 0...]
            pad[0, 1, :] = float("-inf")       # all -inf
            pad[0, 2, 1] = float("-inf")       # [0, -inf, 1, 0...]
            pad[0, 2, 2] = 1.0
            pad[1, 0, 0] = float("nan")        # [NaN, 0...]
            pad[1, 1, 0] = hi                  # extreme finite
            pad[1, 1, 1] = -hi
            pad[1, 2, 0] = 2.0                 # normal row
            pad[1, 2, 1] = -1.0

            p1 = pad.detach().clone().requires_grad_(True)
            xs1 = p1[:, :3, :]
            pd1 = F.softmax(xs1, dim=-1)
            lse1 = torch.logsumexp(xs1, dim=-1)
            dot1 = (pd1 * xs1).sum(dim=-1)
            lse_np = lse1.detach().float().cpu().numpy()
            dot_np = dot1.detach().float().cpu().numpy()

            assert np.isposinf(lse_np[0, 0]) and np.isnan(dot_np[0, 0])
            assert np.isneginf(lse_np[0, 1]) and np.isnan(dot_np[0, 1])
            assert np.isfinite(lse_np[0, 2]) and np.isnan(dot_np[0, 2])
            assert np.isnan(lse_np[1, 0]) and np.isnan(dot_np[1, 0])
            assert np.isfinite(lse_np[1, 1]) and np.isfinite(dot_np[1, 1])
            assert np.isfinite(lse_np[1, 2]) and np.isfinite(dot_np[1, 2])

            dot1.sum().backward()
            g_dot = p1.grad[:, :3, :4].detach().float().cpu().numpy()
            assert np.all(np.isnan(g_dot[0, 0]))
            assert np.all(np.isnan(g_dot[0, 1]))
            assert np.all(np.isnan(g_dot[0, 2]))
            assert np.all(np.isnan(g_dot[1, 0]))
            assert np.all(np.isfinite(g_dot[1, 1]))
            assert np.all(np.isfinite(g_dot[1, 2]))


# ---------------------------------------------------------------------------
# Astra #196 Regressions (P0-1..P0-3, P1-4..P1-7, P2-3)
# ---------------------------------------------------------------------------

def test_p0_1_softmax_dot_preserves_intermediate_u_autograd_observers():
    """Verify u = pd * x hooks, retain_grad (pre & post sum), and autograd.grad(loss, u) match PyTorch 2.11."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        # Pre-sum retain_grad + read-only observer hook
        x = torch.ones((2, 8192), device="cuda", dtype=torch.float32, requires_grad=True)
        pd = F.softmax(x, dim=-1)
        u = pd * x
        u.retain_grad()
        seen = []
        u.register_hook(lambda g: (seen.append(float(g.sum().item())), None)[1])
        u.sum(dim=-1).sum().backward()
        assert len(seen) == 1 and abs(seen[0] - 2.0 * 8192.0) < 1e-2
        assert u.grad is not None
        assert abs(float(u.grad.sum().item()) - 2.0 * 8192.0) < 1e-2
        assert abs(float(x.grad.sum().item()) - 2.0) < 1e-3

        # Pre-sum modifying hook (without retain_grad): scales upstream gradient 3x
        xm = torch.ones((2, 8192), device="cuda", dtype=torch.float32, requires_grad=True)
        um = F.softmax(xm, dim=-1) * xm
        calls = [0]
        def hk(g):
            calls[0] += 1
            return g * 3.0
        um.register_hook(hk)
        um.sum(dim=-1).sum().backward()
        assert calls[0] == 1
        assert abs(float(xm.grad.sum().item()) - 6.0) < 1e-3

        # Post-sum (late!) retain_grad + read-only observer hook
        x2 = torch.ones((2, 8192), device="cuda", dtype=torch.float32, requires_grad=True)
        pd2 = F.softmax(x2, dim=-1)
        u2 = pd2 * x2
        out2 = u2.sum(dim=-1)
        u2.retain_grad()
        seen2 = []
        u2.register_hook(lambda g: (seen2.append(float(g.sum().item())), None)[1])
        out2.sum().backward()
        assert len(seen2) == 1 and abs(seen2[0] - 2.0 * 8192.0) < 1e-2
        assert u2.grad is not None
        assert abs(float(u2.grad.sum().item()) - 2.0 * 8192.0) < 1e-2
        assert abs(float(x2.grad.sum().item()) - 2.0) < 1e-3

        # Post-sum (late!) modifying hook: scales upstream gradient 3x
        xm2 = torch.ones((2, 8192), device="cuda", dtype=torch.float32, requires_grad=True)
        um2 = F.softmax(xm2, dim=-1) * xm2
        outm2 = um2.sum(dim=-1)
        calls2 = [0]
        def hk2(g):
            calls2[0] += 1
            return g * 3.0
        um2.register_hook(hk2)
        outm2.sum().backward()
        assert calls2[0] == 1
        assert abs(float(xm2.grad.sum().item()) - 6.0) < 1e-3

        # Explicit autograd.grad(loss, u) and autograd.grad(loss, (u, x)) incl. modifying hook
        # Matches PyTorch 2.11: terminal target (u,) sees post-hook 3x; joint target (u, x)
        # returns pre-hook 1x for u and post-hook 3x upstream for x.
        x3 = torch.ones((2, 8192), device="cuda", dtype=torch.float32, requires_grad=True)
        pd3 = F.softmax(x3, dim=-1)
        u3 = pd3 * x3
        loss3 = u3.sum(dim=-1).sum()
        u3.register_hook(lambda g: g * 3.0)
        gu3 = torch.autograd.grad(loss3, (u3,), allow_unused=True, retain_graph=True)[0]
        assert gu3 is not None
        assert abs(float(gu3.sum().item()) - 6.0 * 8192.0) < 1e-2
        gu4, gx4 = torch.autograd.grad(loss3, (u3, x3))
        assert gu4 is not None
        assert abs(float(gu4.sum().item()) - 2.0 * 8192.0) < 1e-2
        assert abs(float(gx4.sum().item()) - 6.0) < 1e-3


def test_p0_2_lse_companion_does_not_alias_repeated_outputs():
    """Verify repeated (softmax(x)*x).sum(-1) after logsumexp(x) returns independent storage."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        with torch.no_grad():
            x = torch.ones((2, 8192), device="cuda", dtype=torch.float32)
            pd = F.softmax(x, dim=-1)
            _ = torch.logsumexp(x, dim=-1)
            a = (pd * x).sum(dim=-1)
            b = (pd * x).sum(dim=-1)
            a.add_(5.0)
            c = (pd * x).sum(dim=-1)
            assert abs(float(a[0].item()) - 6.0) < 1e-4
            assert abs(float(b[0].item()) - 1.0) < 1e-4
            assert abs(float(c[0].item()) - 1.0) < 1e-4
            assert a.id != b.id and b.id != c.id

        # Also verify independent outputs under training
        xt = torch.ones((2, 8192), device="cuda", dtype=torch.float32, requires_grad=True)
        pdt = F.softmax(xt, dim=-1)
        _ = torch.logsumexp(xt, dim=-1)
        at = (pdt * xt).sum(dim=-1)
        bt = (pdt * xt).sum(dim=-1)
        assert at.id != bt.id
        (at.sum() + 2.0 * bt.sum()).backward()
        assert abs(float(xt.grad.sum().item()) - 6.0) < 1e-3


def test_p0_3_fp16_auto_fusion_preserves_underflow_parity_bf16_stays_fused():
    """Verify FP16 auto-fusion declines when FP16 softmax underflows exp(-18) to 0, while BF16 matches PT & stays fused."""
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        V = 151936
        # FP16: exp(-18) < FP16 min subnormal -> softmax tail is 0.0 -> dot=0, g0~0.9976, g1=0
        x16 = torch.full((2, V), -18.0, device="cuda", dtype=torch.float16, requires_grad=True)
        with torch.no_grad():
            x16[:, 0] = 0.0
        pd16 = F.softmax(x16, dim=-1)
        o16 = (pd16 * x16).sum(dim=-1)
        o16.sum().backward()
        assert float(o16[0].item()) == 0.0
        assert abs(float(x16.grad[0, 0].item()) - 0.997559) < 5e-3
        assert float(x16.grad[0, 1].item()) == 0.0

        # FP16 no_grad (exp(lp)*lp).sum(-1) also preserves FP16 underflow
        with torch.no_grad():
            lp16 = F.log_softmax(x16.detach(), dim=-1)
            e16 = (torch.exp(lp16) * lp16).sum(dim=-1)
            # Exact PT 2.11 FP16 value is ~ -0.002304 (from token 0 only; tail exp(-18) underflows
            # to 0 in FP16), vs wrong FP32-fused ~ -0.0439.
            assert abs(float(e16[0].item()) - (-0.002304)) < 5e-4

        # BF16: 8-bit exponent represents exp(-18) accurately -> fused matches PT 2.11 (~ -0.0415, g0 ~ 1.039)
        xbf = torch.full((2, V), -18.0, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with torch.no_grad():
            xbf[:, 0] = 0.0
        pdbf = F.softmax(xbf, dim=-1)
        obf = (pdbf * xbf).sum(dim=-1)
        obf.sum().backward()
        assert abs(float(obf[0].item()) - (-0.0415039)) < 5e-3
        assert abs(float(xbf.grad[0, 0].item()) - 1.03906) < 1e-2


def test_p0_1_bf16_auto_softmax_dot_preserves_intermediate_rounding_and_sign():
    """Verify BF16 auto softmax-dot preserves intermediate BF16 probability rounding (incl. sign flip on [1000*3, -100])."""
    import jittor.backends.cuda.kernels.nn.softmax_cuda as _sm_cu

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        V = 151936
        x = torch.full((2, V), -100.0, device="cuda", dtype=torch.bfloat16)
        x[:, :3] = 1000.0
        g_val = torch.tensor([1.0, 2.5], device="cuda", dtype=torch.bfloat16)

        # Materialized BF16 reference (exact PyTorch 2.11 behavior: g[0,:3] == -0.318359375, g[1,:3] == -0.7890625)
        xr = x.clone().detach().requires_grad_(True)
        pdr = F.softmax(xr, dim=-1)
        pdr.sync()
        ur = pdr * xr
        ur.sync()
        outr = ur.sum(dim=-1)
        (outr * g_val).sum().backward()

        # Fused BF16 path (verifying _FusedStridedSoftmaxDot actually ran!)
        xf = x.clone().detach().requires_grad_(True)
        orig_exec = _sm_cu._FusedStridedSoftmaxDot.execute
        hits = [0]
        def _spy(self_fn, *args, **kwargs):
            hits[0] += 1
            return orig_exec(self_fn, *args, **kwargs)
        _sm_cu._FusedStridedSoftmaxDot.execute = _spy
        try:
            pdf = F.softmax(xf, dim=-1)
            outf = (pdf * xf).sum(dim=-1)
        finally:
            _sm_cu._FusedStridedSoftmaxDot.execute = orig_exec
        assert hits[0] == 1, f"expected fused _FusedStridedSoftmaxDot for BF16 V={V}, got {hits[0]}"
        (outf * g_val).sum().backward()

        assert outf.tolist() == outr.tolist()
        assert abs(float(xf.grad[0, 0].item()) - (-0.318359375)) < 1e-4
        assert abs(float(xf.grad[1, 0].item()) - (-0.7890625)) < 1e-4
        assert float(xf.grad[0, 3].item()) == 0.0
        np.testing.assert_allclose(
            xf.grad.float().cpu().numpy(), xr.grad.float().cpu().numpy(), rtol=0.0, atol=0.0
        )

        # Also verify BF16 create_graph=True matches exact PyTorch 2.11 sign & magnitude
        xcg = x.clone().detach().requires_grad_(True)
        ocg = (F.softmax(xcg, dim=-1) * xcg).sum(dim=-1)
        gcg = torch.autograd.grad((ocg * g_val).sum(), (xcg,), create_graph=True)[0]
        assert abs(float(gcg[0, 0].item()) - (-0.318359375)) < 1e-4
        assert abs(float(gcg[1, 0].item()) - (-0.7890625)) < 1e-4

        # Also verify fused logsumexp + companion dot in BF16 (verl entropy_from_logits pattern)
        xe = x.clone().detach().requires_grad_(True)
        pde = F.softmax(xe, dim=-1)
        ent = torch.logsumexp(xe, dim=-1) - torch.sum(pde * xe, dim=-1)
        (ent * g_val).sum().backward()
        xe_ref = x.clone().detach().requires_grad_(True)
        pde_ref = F.softmax(xe_ref, dim=-1)
        pde_ref.sync()
        ent_ref = torch.logsumexp(xe_ref, dim=-1) - torch.sum((pde_ref * xe_ref).contiguous(), dim=-1)
        np.testing.assert_array_equal(
            ent.float().detach().cpu().numpy(), ent_ref.float().detach().cpu().numpy()
        )
        # PyTorch 2.11 rounds logsumexp to 1000 in BF16. Its contribution is
        # exp(1000 - 1000) = 1 on each peak, including in the companion path.
        expected = np.zeros((2, V), dtype=np.float32)
        expected[0, :3] = 1.3203125
        expected[1, :3] = 3.28125
        np.testing.assert_array_equal(xe.grad.float().cpu().numpy(), expected)


def test_p1_2_strided_lse_and_fused_losses_do_not_leak_discarded_graphs():
    """Verify discarded strided LSE, softmax-dot, and log_softmax-gather graphs collect with 0 live tensors."""
    import gc
    import weakref

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        # 1. Repeated discarded strided LSE forwards (width=4097)
        in_refs, out_refs = [], []
        for _ in range(4):
            xs = torch.randn(2, 4, 4097, device="cuda", dtype=torch.float32, requires_grad=True)
            lse = torch.logsumexp(xs[:, :2, :], dim=-1)
            in_refs.append(weakref.ref(xs))
            out_refs.append(weakref.ref(lse))
            del xs, lse
        gc.collect()
        jt.gc()
        assert sum(r() is not None for r in in_refs) == 0
        assert sum(r() is not None for r in out_refs) == 0

        # 2. Repeated discarded verl entropy forwards (strided LSE companion + SoftmaxDot, width=4103)
        in_refs2, out_refs2 = [], []
        for _ in range(4):
            xs = torch.randn(2, 4, 4103, device="cuda", dtype=torch.float32, requires_grad=True)
            sl = xs[:, :2, :]
            pd = F.softmax(sl, dim=-1)
            ent = torch.logsumexp(sl, dim=-1) - (pd * sl).sum(dim=-1)
            in_refs2.append(weakref.ref(xs))
            out_refs2.append(weakref.ref(ent))
            del xs, sl, pd, ent
        gc.collect()
        jt.gc()
        assert sum(r() is not None for r in in_refs2) == 0
        assert sum(r() is not None for r in out_refs2) == 0

        # 3. Ordinary backward on strided LSE also releases inputs & outputs cleanly
        in_refs3, out_refs3 = [], []
        for _ in range(4):
            xs = torch.randn(2, 4, 4097, device="cuda", dtype=torch.float32, requires_grad=True)
            lse = torch.logsumexp(xs[:, :2, :], dim=-1)
            lse.sum().backward()
            in_refs3.append(weakref.ref(xs))
            out_refs3.append(weakref.ref(lse))
            del xs, lse
        gc.collect()
        jt.gc()
        assert sum(r() is not None for r in in_refs3) == 0
        assert sum(r() is not None for r in out_refs3) == 0

        # 4. In-place mutation of strided LSE STILL raises even if `lse` is deleted before `loss.backward()`
        for do_sync, del_lse in ((True, False), (True, True), (False, False)):
            xs = torch.randn(2, 4, 4097, device="cuda", dtype=torch.float32, requires_grad=True)
            lse = torch.logsumexp(xs[:, :2, :], dim=-1)
            loss = lse.sum()
            if do_sync:
                jt.sync([lse])
            with torch.no_grad():
                lse.view(-1).add_(1.0)
            if del_lse:
                del lse
                gc.collect()
            with pytest.raises(RuntimeError):
                loss.backward()


def test_p1_4_inplace_mutation_checks_direct_and_view_aliases():
    """Verify Torch-exact saved-tensor mutation semantics for log_softmax.gather, softmax-dot (>4096), and strided LSE."""
    import jittor.backends.cuda.kernels.nn.softmax_cuda as _sm_cu

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        rng = np.random.default_rng(196)
        W = 4103
        x_base = torch.tensor(rng.standard_normal((4, W)).astype(np.float32), device="cuda")
        idx = torch.tensor(rng.integers(0, W, size=(4, 1)), device="cuda", dtype=torch.int64)

        xr = x_base.clone().detach().requires_grad_(True)
        F.log_softmax(xr, dim=-1).gather(dim=-1, index=idx).sum().backward()
        ref_g = xr.grad.detach().cpu().numpy()

        # Mutating source x after log_softmax.gather out.sync() MUST SUCCEED with pre-mutation grads
        for mut_fn, inline in (
            (lambda t: t.add_(99.0), False),
            (lambda t: t.zero_(), False),
            (lambda t: t.view(-1).zero_(), False),
            (lambda t: t[:, :512].fill_(99.0), False),
            (lambda t: t.zero_(), True),
        ):
            xm = x_base.clone().detach().requires_grad_(True)
            if inline:
                out = F.log_softmax(xm, dim=-1).gather(dim=-1, index=idx)
            else:
                lp = F.log_softmax(xm, dim=-1)
                out = lp.gather(dim=-1, index=idx)
            jt.sync([out])
            with torch.no_grad():
                mut_fn(xm)
            jt.sync([xm])
            out.sum().backward()
            np.testing.assert_allclose(xm.grad.detach().cpu().numpy(), ref_g, rtol=1e-5, atol=1e-5)

        # create_graph=True after x.zero_() MUST also succeed
        xcg = x_base.clone().detach().requires_grad_(True)
        out_cg = F.log_softmax(xcg, dim=-1).gather(dim=-1, index=idx)
        jt.sync([out_cg])
        with torch.no_grad():
            xcg.zero_()
        g_cg = torch.autograd.grad(out_cg.sum(), (xcg,), create_graph=True)[0]
        np.testing.assert_allclose(g_cg.detach().cpu().numpy(), ref_g, rtol=1e-5, atol=1e-5)

        # Mutating intermediate lp (direct & view-alias) after gather MUST RAISE
        for mut_fn in (lambda t: t.add_(1.0), lambda t: t.view(-1).add_(1.0)):
            xm = x_base.clone().detach().requires_grad_(True)
            lp = F.log_softmax(xm, dim=-1)
            out = lp.gather(dim=-1, index=idx)
            jt.sync([out])
            with torch.no_grad():
                mut_fn(lp)
            with pytest.raises(RuntimeError):
                out.sum().backward()

        # Mutating intermediate pd (direct & view-alias) after fused softmax-dot (width=4103 > 4096) MUST RAISE
        for mut_fn in (lambda t: t.add_(1.0), lambda t: t.view(-1).add_(1.0)):
            xm = x_base.clone().detach().requires_grad_(True)
            orig_exec = _sm_cu._FusedStridedSoftmaxDot.execute
            hits = [0]
            def _spy(self_fn, *args, **kwargs):
                hits[0] += 1
                return orig_exec(self_fn, *args, **kwargs)
            _sm_cu._FusedStridedSoftmaxDot.execute = _spy
            try:
                pd = F.softmax(xm, dim=-1)
                out = (pd * xm).sum(dim=-1)
            finally:
                _sm_cu._FusedStridedSoftmaxDot.execute = orig_exec
            assert hits[0] == 1, f"expected fused _FusedStridedSoftmaxDot at width={W}"
            jt.sync([out])
            with torch.no_grad():
                mut_fn(pd)
            with pytest.raises(RuntimeError):
                out.sum().backward()

        # Mutating lse after strided logsumexp MUST RAISE
        xs = torch.randn(2, 4, 4097, device="cuda", dtype=torch.float32, requires_grad=True)
        lse = torch.logsumexp(xs[:, :2, :], dim=-1)
        jt.sync([lse])
        with torch.no_grad():
            lse.add_(1.0)
        with pytest.raises(RuntimeError):
            lse.sum().backward()


def test_p1_5_softmax_dot_create_graph_large_offset_extreme_and_hvp():
    """Verify create_graph=True on >4096 fused softmax-dot handles large offsets, extreme finite FP32/BF16, and true -inf."""
    import jittor.backends.cuda.kernels.nn.softmax_cuda as _sm_cu

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        xu = torch.full((2, 8192), 1e8, device="cuda", dtype=torch.float32, requires_grad=True)
        pdu = F.softmax(xu, dim=-1)
        ou = (pdu * xu).sum(dim=-1)
        gu = torch.autograd.grad(ou.sum(), (xu,), create_graph=True)[0]
        assert abs(float(gu.sum().item()) - 2.0) < 1e-4

        # Shift-invariance of 1st-order & 2nd-order HVP at fused width 4103 (> 4096)
        rng = np.random.default_rng(1965)
        W = 4103
        x0 = torch.tensor(rng.standard_normal((2, W)).astype(np.float32), device="cuda", requires_grad=True)
        v = torch.tensor(rng.standard_normal((2, W)).astype(np.float32), device="cuda")
        x1 = (x0.detach() + 1e5).requires_grad_(True)
        orig_exec = _sm_cu._FusedStridedSoftmaxDot.execute
        hits = [0]
        def _spy(self_fn, *args, **kwargs):
            hits[0] += 1
            return orig_exec(self_fn, *args, **kwargs)
        _sm_cu._FusedStridedSoftmaxDot.execute = _spy
        try:
            o0 = (F.softmax(x0, dim=-1) * x0).sum(dim=-1).sum()
            o1 = (F.softmax(x1, dim=-1) * x1).sum(dim=-1).sum()
        finally:
            _sm_cu._FusedStridedSoftmaxDot.execute = orig_exec
        assert hits[0] == 2, f"expected 2 fused _FusedStridedSoftmaxDot hits at width={W}, got {hits[0]}"
        g0 = torch.autograd.grad(o0, (x0,), create_graph=True)[0]
        h0 = torch.autograd.grad((g0 * v).sum(), (x0,))[0]
        g1 = torch.autograd.grad(o1, (x1,), create_graph=True)[0]
        h1 = torch.autograd.grad((g1 * v).sum(), (x1,))[0]
        np.testing.assert_allclose(g1.detach().cpu().numpy(), g0.detach().cpu().numpy(), rtol=2e-3, atol=2e-3)
        np.testing.assert_allclose(h1.detach().cpu().numpy(), h0.detach().cpu().numpy(), rtol=5e-3, atol=5e-3)

        # Extreme finite FP32 & BF16 [3e38, -3e38, 0, ...] (width 8192): no NaN in 1st-order or HVP
        for dt in (torch.float32, torch.bfloat16):
            xe_base = torch.zeros((1, 8192), device="cuda", dtype=dt)
            xe_base[0, 0] = 3e38
            xe_base[0, 1] = -3e38
            xe = xe_base.detach().requires_grad_(True)
            oe = (F.softmax(xe, dim=-1) * xe).sum(dim=-1)
            ge = torch.autograd.grad(oe.sum(), (xe,), create_graph=True)[0]
            ge_np = ge.float().detach().cpu().numpy()
            assert np.all(np.isfinite(ge_np)), f"unexpected NaN/Inf in {dt} 1st-order grad: {ge_np[0, :4]}"
            assert abs(float(ge_np[0, 0]) - 1.0) < 1e-4
            assert float(ge_np[0, 1]) == 0.0
            assert float(ge_np[0, 2]) == 0.0
            ve = torch.zeros_like(xe)
            ve[0, 0] = 1.0
            he = torch.autograd.grad((ge * ve).sum(), (xe,))[0]
            he_np = he.float().detach().cpu().numpy()
            assert np.all(np.isfinite(he_np)) and np.max(np.abs(he_np)) == 0.0

        # True -inf entry MUST still produce NaN in create_graph=True (preserving IEEE 0 * -inf = NaN)
        xni_base = torch.zeros((1, 8192), device="cuda", dtype=torch.float32)
        xni_base[0, 1] = float("-inf")
        xni = xni_base.detach().requires_grad_(True)
        oni = (F.softmax(xni, dim=-1) * xni).sum(dim=-1)
        gni = torch.autograd.grad(oni.sum(), (xni,), create_graph=True)[0]
        assert np.all(np.isnan(gni.detach().cpu().numpy()))


@pytest.mark.parametrize("expanded", [False, True])
def test_pending_3d_gather_checks_original_index_version(expanded):
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x = torch.ones((2, 3, 32), device="cuda", requires_grad=True)
        raw = torch.zeros((1 if expanded else 2, 3, 16), dtype=torch.long, device="cuda")
        index = raw.expand(2, 3, 16) if expanded else raw
        out = (x * 2.0).gather(-1, index)
        out.sync()
        raw.fill_(2)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            out.sum().backward()


def test_relative_attention_checks_saved_gather_indices():
    from unittest.mock import patch
    from jittor.backends.cuda.kernels.indexing import gather_cuda as gather

    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        q, k, pk, pq = [torch.randn((2, n, 32), device="cuda", requires_grad=True)
                        for n in (16, 16, 32, 32)]
        raw = torch.zeros((1, 16, 16), dtype=torch.long, device="cuda")
        raw.sync()  # Materialize the compact table before expanding across heads.
        assert raw._storage_is_contiguous()
        index = raw.expand(2, 16, 16)
        mask = torch.ones((1, 1, 1, 16), device="cuda", dtype=torch.bool)
        scores = (torch.bmm(q, k.transpose(-1, -2))
                  + torch.bmm(q, pk.transpose(-1, -2)).gather(-1, index)
                  + torch.bmm(k, pq.transpose(-1, -2)).gather(-1, index).transpose(-1, -2))
        fwd = "run_fused_2bmm_gather_masked_softmax_fwd"
        with patch.object(gather, fwd, wraps=getattr(gather, fwd)) as fused:
            out = F.softmax(scores.view(1, 2, 16, 16).masked_fill(~mask, -1e9), dim=-1)
            fused.assert_called_once()
        out.sync()
        raw.fill_(1)
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            (out * out).sum().backward()


def test_p1_6_torch_gather_negative_index_rejected_across_all_paths():
    """Verify negative gather indices raise specific bounds diagnostics across fused, synced, plain, train & no_grad."""
    from _helpers.child_process import run_python_child

    cases = [
        ("k1_nograd", "4096"),
        ("k1_train", "4096"),
        ("k2_nograd", "4096"),
        ("k2_train", "4096"),
        ("k1_create_graph", "4096"),
        ("k1_observed_lp", "4096"),
        ("k2_synced_lp_train", "8192"),
        ("k2_synced_lp_nograd", "8192"),
        ("k1_synced_lp_train", "8192"),
        ("plain_2d_train", "8192"),
        ("plain_2d_nograd", "8192"),
        ("plain_dim0_nograd", "4"),
        ("direct_cuda", "32"),
        ("direct_cuda_ls", "4096"),
        ("relative_train", "32"),
        ("relative_train_retained", "32"),
        ("relative_nograd", "32"),
        ("relative_unfused", "32"),
    ]
    script = (
        "import sys, jittor as jt, torch, torch.nn.functional as F\n"
        "jt.flags.use_cuda = 1\n"
        "mode = sys.argv[1]\n"
        "if mode.startswith('relative_'):\n"
        "    from unittest.mock import patch\n"
        "    from jittor.backends.cuda.kernels.indexing import gather_cuda as gather\n"
        "    train = mode != 'relative_nograd'\n"
        "    kernel = ('run_fused_2bmm_gather_masked_softmax_fwd' if train else\n"
        "              '_fused_2gather_masked_softmax_tiled_src')\n"
        "    with torch.set_grad_enabled(train):\n"
        "        q, k, pk, pq = [torch.randn((2,n,32),device='cuda',requires_grad=True) for n in (16,16,32,32)]\n"
        "        mask = torch.zeros((1,1,1,16),device='cuda',dtype=torch.bool)\n"
        "        raw = torch.full((1,16,16),-1,device='cuda',dtype=torch.long)\n"
        "        raw.sync()\n"
        "        assert raw._storage_is_contiguous()\n"
        "        idx = raw.expand(2,16,16)\n"
        "        s = (torch.bmm(q,k.transpose(-1,-2)) + torch.bmm(q,pk.transpose(-1,-2)).gather(-1,idx)\n"
        "             + torch.bmm(k,pq.transpose(-1,-2)).gather(-1,idx).transpose(-1,-2))\n"
        "        if mode == 'relative_unfused':\n"
        "            s.retain_grad()\n"
        "        with patch.object(gather, kernel, wraps=getattr(gather, kernel)) as fused:\n"
        "            out = F.softmax(s.view(1,2,16,16).masked_fill(~mask,-1e9),dim=-1)\n"
        "            assert fused.call_count == int(mode != 'relative_unfused')\n"
        # Mock call args hold the logical masked logits. Release them and
        # the score tensor to exercise the fused bounds check in isolation.
        "        fused.reset_mock()\n"
        "        if mode != 'relative_train_retained':\n"
        "            del s\n"
        # Wait for the device trap. For the isolated cases, submit only
        # dependencies of the requested output, excluding weak-sync roots.
        "        out.sync(device_sync=True, weak_sync=(mode == 'relative_train_retained'))\n"
        "elif mode == 'direct_cuda':\n"
        "    from jittor.backends.cuda.kernels.indexing.gather_cuda import _gather_last_dim_cuda\n"
        "    with torch.no_grad():\n"
        "        x = torch.zeros((1, 2, 32), device='cuda')\n"
        "        idx = torch.full((1, 2, 1), -1, device='cuda', dtype=torch.long)\n"
        "        _gather_last_dim_cuda(x, -1, idx).sync(device_sync=True)\n"
        "elif mode == 'direct_cuda_ls':\n"
        "    from jittor.backends.cuda.kernels.indexing.gather_cuda import _gather_last_dim_cuda\n"
        "    with torch.no_grad():\n"
        "        x = F.log_softmax(torch.zeros((2, 4096), device='cuda') + 0.0, dim=-1)\n"
        "        idx = torch.full((2, 2), -1, device='cuda', dtype=torch.long)\n"
        "        _gather_last_dim_cuda(x, -1, idx).sync(device_sync=True)\n"
        "elif mode == 'plain_dim0_nograd':\n"
        "    with torch.no_grad():\n"
        "        x = torch.zeros((4, 16), device='cuda', dtype=torch.float32)\n"
        "        idx = torch.full((2, 16), -1, device='cuda', dtype=torch.int64)\n"
        "        out = x.gather(0, idx)\n"
        "        jt.sync_all(True)\n"
        "elif mode.startswith('plain_2d_'):\n"
        "    req = (mode == 'plain_2d_train')\n"
        "    x = torch.zeros((2, 8192), device='cuda', dtype=torch.float32, requires_grad=req)\n"
        "    x.sync()\n"
        "    idx = torch.full((2, 2), -1, device='cuda', dtype=torch.int64)\n"
        "    if req:\n"
        "        out = x.gather(-1, idx)\n"
        "        out.sum().backward()\n"
        "    else:\n"
        "        with torch.no_grad():\n"
        "            out = x.gather(-1, idx)\n"
        "    jt.sync_all(True)\n"
        "elif 'synced_lp' in mode:\n"
        "    req = ('nograd' not in mode)\n"
        "    k = 2 if mode.startswith('k2') else 1\n"
        "    x = torch.zeros((2, 8192), device='cuda', dtype=torch.float32, requires_grad=req)\n"
        "    if req:\n"
        "        lp = F.log_softmax(x, dim=-1)\n"
        "        lp.sync()\n"
        "        idx = torch.full((2, k), -1, device='cuda', dtype=torch.int64)\n"
        "        out = lp.gather(-1, idx)\n"
        "        out.sum().backward()\n"
        "    else:\n"
        "        with torch.no_grad():\n"
        "            lp = F.log_softmax(x, dim=-1)\n"
        "            lp.sync()\n"
        "            idx = torch.full((2, k), -1, device='cuda', dtype=torch.int64)\n"
        "            out = lp.gather(-1, idx)\n"
        "    jt.sync_all(True)\n"
        "else:\n"
        "    x = torch.randn(2, 4096, device='cuda', dtype=torch.float32, requires_grad=('nograd' not in mode))\n"
        "    k = 2 if mode.startswith('k2') else 1\n"
        "    idx = torch.full((2, k), -1, device='cuda', dtype=torch.int64)\n"
        "    if 'nograd' in mode:\n"
        "        with torch.no_grad():\n"
        "            out = F.log_softmax(x, dim=-1).gather(dim=-1, index=idx)\n"
        "            jt.sync_all(True)\n"
        "    elif mode == 'k1_create_graph':\n"
        "        out = F.log_softmax(x, dim=-1).gather(dim=-1, index=idx)\n"
        "        torch.autograd.grad(out.sum(), (x,), create_graph=True)\n"
        "        jt.sync_all(True)\n"
        "    elif mode == 'k1_observed_lp':\n"
        "        lp = F.log_softmax(x, dim=-1)\n"
        "        lp.retain_grad()\n"
        "        out = lp.gather(dim=-1, index=idx)\n"
        "        out.sum().backward()\n"
        "        jt.sync_all(True)\n"
        "    else:\n"
        "        out = F.log_softmax(x, dim=-1).gather(dim=-1, index=idx)\n"
        "        out.sum().backward()\n"
        "        jt.sync_all(True)\n"
        "print('UNEXPECTED_SUCCESS')\n"
    )
    for case, expected_size in cases:
        proc = run_python_child(
            ["-c", script, case], env={"JITTOR_TORCH_SHIM": "1"}, timeout=120,
        )
        combined = proc.stdout + "\n" + proc.stderr
        assert proc.returncode != 0, (
            f"Negative index should have failed for {case}; output={combined!r}"
        )
        assert "UNEXPECTED_SUCCESS" not in proc.stdout
        axis = 2 if (case.startswith("relative_") or case == "direct_cuda") else (0 if case == "plain_dim0_nograd" else 1)
        assert f"index -1 is out of bounds for dimension {axis} with size {expected_size}" in combined, (
            f"Expected explicit bounds diagnostic for {case} (size {expected_size}), got:\n{combined}"
        )


def test_p2_3_fused_entropy_sign_validation():
    """Verify fused_entropy_from_logits enforces sign in (+1.0, -1.0) consistently across inference and training."""
    with jt.flag_scope(use_cuda=1):
        from jittor.backends.cuda.kernels.nn.softmax_cuda import fused_entropy_from_logits
        x = torch.randn(2, 64, device="cuda", dtype=torch.float32, requires_grad=True)
        h_pos = fused_entropy_from_logits(x, sign=1.0)
        h_neg = fused_entropy_from_logits(x, sign=-1.0)
        np.testing.assert_allclose(h_pos.detach().cpu().numpy(), -h_neg.detach().cpu().numpy(), rtol=1e-5, atol=1e-5)
        with pytest.raises(ValueError):
            fused_entropy_from_logits(x, sign=2.0)
        with torch.no_grad():
            with pytest.raises(ValueError):
                fused_entropy_from_logits(x.detach(), sign=0.5)
