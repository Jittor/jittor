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
        B, S, V = 1, 512, 151936
        x = torch.zeros(B, S, V, device="cuda", dtype=torch.bfloat16).requires_grad_(True)
        idx = torch.randint(0, V, (B, S, 1), device="cuda", dtype=torch.long)
        jt.sync_all(True)
        jt.gc()
        base_mb = torch.cuda.memory_allocated() / (1024 * 1024)
        torch.cuda.reset_peak_memory_stats()

        y = F.log_softmax(x[0], dim=-1).gather(dim=-1, index=idx[0])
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
        rng = np.random.default_rng(99)
        x_np = rng.standard_normal((5, 8197)).astype(np.float32)
        x_np[1, 7] = np.nan
        x_np[2, 13] = np.inf
        x_np[3, :] = -np.inf
        x_np[4, 5] = -np.inf

        x = torch.tensor(x_np, device="cuda", dtype=torch.float32).requires_grad_(True)
        y = torch.logsumexp(x, dim=-1)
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


def test_hooked_var_ids_released_on_tensor_gc():
    """P1-C: _HOOKED_VAR_IDS does not leak when hooked tensors are garbage-collected."""
    import gc
    from jittor._core.hooks import _HOOKED_VAR_IDS
    with jt.flag_scope(use_cuda=1):
        gc.collect()
        jt.gc()
        before = len(_HOOKED_VAR_IDS)
        for _ in range(100):
            t = torch.ones((4,), device="cuda", requires_grad=True)
            t.register_hook(lambda g: g)
            del t
        jt.sync_all()
        gc.collect()
        jt.gc()
        gc.collect()
        assert len(_HOOKED_VAR_IDS) == before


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
