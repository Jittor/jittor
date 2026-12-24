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
            ent = fused_entropy_from_logits(x, keepdim=False, sign=1.0)
            assert ent.shape == (2, 16) and ent.dtype == dtype and ent.device.type == "cuda"
            assert np.max(np.abs(ent.float().cpu().numpy() - ent_ref)) < tol_y

            # Automatic no_grad fusion of -(exp(log_softmax(x)) * log_softmax(x)).sum(-1)
            lp = F.log_softmax(x, dim=-1)
            ent_ng = -(torch.exp(lp) * lp).sum(-1)
            assert np.max(np.abs(ent_ng.float().cpu().numpy() - ent_ref)) < tol_y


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
