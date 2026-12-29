"""Regression tests for native SM80+ BF16 D=64/128 SDPA training without cuDNN 9."""

import math
import numpy as np
import pytest

import jittor as jt
import jittor.nn.functional as F
from _helpers.capability import require_accelerator
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as cudnn_attn
from jittor.backends.cuda.kernels.nn import flash_attention_cuda as flash_attn
from jittor.nn.functional import attention as jt_attn


def _require_sm80():
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1):
        if not cudnn_attn._fa2_sm80_available():
            pytest.skip("Requires CUDA SM80+")


def _fp32_sdpa_ref(q_np, k_np, v_np, do_np, is_causal, scale):
    q = q_np.astype(np.float32)
    k = k_np.astype(np.float32)
    v = v_np.astype(np.float32)
    do = do_np.astype(np.float32)
    B, Hq, Sq, D = q.shape
    _, Hkv, Skv, _ = k.shape
    g = Hq // Hkv
    k_exp = np.repeat(k, g, axis=1) if g > 1 else k
    v_exp = np.repeat(v, g, axis=1) if g > 1 else v
    sf = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    s = np.matmul(q, np.swapaxes(k_exp, -1, -2)) * sf
    if is_causal:
        mask = np.triu(np.ones((Sq, Skv), dtype=bool), k=1)
        s = np.where(mask[None, None, :, :], -1e30, s)
    s_max = np.max(s, axis=-1, keepdims=True)
    p = np.exp(s - s_max)
    if is_causal:
        p = np.where(mask[None, None, :, :], 0.0, p)
    p = p / np.sum(p, axis=-1, keepdims=True)
    out = np.matmul(p, v_exp)
    dp = np.matmul(do, np.swapaxes(v_exp, -1, -2))
    delta = np.sum(out * do, axis=-1, keepdims=True)
    ds = p * (dp - delta)
    if is_causal:
        ds = np.where(mask[None, None, :, :], 0.0, ds)
    dq = np.matmul(ds, k_exp) * sf
    dk_exp = np.matmul(np.swapaxes(ds, -1, -2), q) * sf
    dv_exp = np.matmul(np.swapaxes(p, -1, -2), do)
    if g > 1:
        dk = dk_exp.reshape(B, Hkv, g, Skv, D).sum(axis=2)
        dv = dv_exp.reshape(B, Hkv, g, Skv, D).sum(axis=2)
    else:
        dk, dv = dk_exp, dv_exp
    return out, dq, dk, dv


def _err(a, b):
    na = float(np.linalg.norm(a - b))
    nb = float(np.linalg.norm(b))
    return na if nb < 1e-6 else (na / nb)


@pytest.mark.parametrize(
    "B,Hq,Hkv,Sq,Skv,D,causal,scale,layout_mode,expect_native_d64",
    [
        (2, 8, 8, 256, 256, 64, True, None, "bhsd", True),
        (2, 8, 8, 256, 256, 64, True, None, "bshd", True),
        (2, 8, 8, 256, 256, 64, False, None, "bshd", True),
        (2, 8, 8, 128, 128, 64, True, None, "mixed", True),
        (2, 16, 4, 192, 192, 64, True, None, "bshd", True),
        (2, 8, 2, 130, 77, 64, False, 0.1, "bhsd", True),
        (2, 4, 4, 130, 77, 64, True, None, "bshd", True),
        (2, 4, 4, 77, 130, 64, True, None, "bhsd", True),
        (2, 4, 4, 17, 33, 64, True, None, "bhsd", True),
        (2, 4, 4, 128, 128, 64, True, None, "offset_aligned", True),
        (2, 4, 4, 128, 128, 64, True, None, "offset_misaligned", True),
        (2, 4, 4, 64, 64, 64, True, 0.0, "bhsd", True),
        (2, 4, 4, 64, 64, 64, True, -0.125, "bhsd", True),
        (2, 4, 4, 32, 1, 64, False, None, "bhsd", False),
        (2, 4, 4, 32, 32, 128, True, None, "bhsd", False),
        (4, 16, 16, 256, 256, 128, True, None, "bshd", False),
    ],
)
def test_native_bf16_fa2_training_accuracy(
    monkeypatch, B, Hq, Hkv, Sq, Skv, D, causal, scale, layout_mode, expect_native_d64
):
    _require_sm80()
    # Force no-cuDNN mode so native FA2 admission is exercised directly even on cuDNN 9 hosts.
    monkeypatch.setattr(cudnn_attn, "_library", lambda: None)
    calls = {"d64": 0}
    orig_d64 = flash_attn._bf16_mma_fa2_d64_forward_with_stats

    def _spy_d64(*args, **kwargs):
        calls["d64"] += 1
        return orig_d64(*args, **kwargs)

    monkeypatch.setattr(flash_attn, "_bf16_mma_fa2_d64_forward_with_stats", _spy_d64)
    monkeypatch.setattr(cudnn_attn, "_FA2_D64_FWD_STATS", [None])

    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(1234 + Sq + Skv + D)
        q_in = jt.array((rng.standard_normal((B, Hq, Sq, D)) * 0.5).astype(np.float32)).bfloat16()
        k_in = jt.array((rng.standard_normal((B, Hkv, Skv, D)) * 0.5).astype(np.float32)).bfloat16()
        v_in = jt.array((rng.standard_normal((B, Hkv, Skv, D)) * 0.5).astype(np.float32)).bfloat16()
        do_in = jt.array((rng.standard_normal((B, Hq, Sq, D)) * 0.5).astype(np.float32)).bfloat16()
        ref_o, ref_dq, ref_dk, ref_dv = _fp32_sdpa_ref(
            q_in.float32().numpy(), k_in.float32().numpy(),
            v_in.float32().numpy(), do_in.float32().numpy(), causal, scale,
        )

        do_use = do_in
        if layout_mode == "bshd":
            q0 = q_in.transpose(0, 2, 1, 3).contiguous().detach().start_grad()
            k0 = k_in.transpose(0, 2, 1, 3).contiguous().detach().start_grad()
            v0 = v_in.transpose(0, 2, 1, 3).contiguous().detach().start_grad()
            q, k, v = q0.transpose(0, 2, 1, 3), k0.transpose(0, 2, 1, 3), v0.transpose(0, 2, 1, 3)
            do_use = do_in.transpose(0, 2, 1, 3).contiguous().transpose(0, 2, 1, 3)
        elif layout_mode == "mixed":
            q0 = q_in.transpose(0, 2, 1, 3).contiguous().detach().start_grad()
            k0 = k_in.detach().start_grad()
            v0 = v_in.transpose(0, 2, 1, 3).contiguous().detach().start_grad()
            q, k, v = q0.transpose(0, 2, 1, 3), k0, v0.transpose(0, 2, 1, 3)
        elif layout_mode in ("offset_aligned", "offset_misaligned"):
            pad = 8 if layout_mode == "offset_aligned" else 1
            n_q = int(q_in.numel())
            q_flat = jt.zeros((n_q + pad,), dtype="bfloat16")
            q_flat[pad:] = q_in.reshape((-1,))
            q0 = q_flat.detach().start_grad()
            q = q0[pad:].reshape((B, Hq, Sq, D))
            k0 = k_in.detach().start_grad()
            v0 = v_in.detach().start_grad()
            k, v = k0, v0
            do_flat = jt.zeros((n_q + pad,), dtype="bfloat16")
            do_flat[pad:] = do_in.reshape((-1,))
            do_use = do_flat[pad:].reshape((B, Hq, Sq, D))
        else:
            q0 = q_in.detach().start_grad()
            k0 = k_in.detach().start_grad()
            v0 = v_in.detach().start_grad()
            q, k, v = q0, k0, v0

        jt_attn.LAST_FUSED_KERNEL[0] = None
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, scale=scale, enable_gqa=(Hq != Hkv)
        )
        loss = (out * do_use).sum()
        dq0, dk0, dv0 = jt.grad(loss, [q0, k0, v0])
        jt.sync_all(True)

        if expect_native_d64:
            assert calls["d64"] == 1
        else:
            assert calls["d64"] == 0
            assert jt_attn.LAST_FUSED_KERNEL[0] is None

        o_got = out.float32().numpy()
        if layout_mode == "bshd":
            dq_got = dq0.transpose(0, 2, 1, 3).float32().numpy()
            dk_got = dk0.transpose(0, 2, 1, 3).float32().numpy()
            dv_got = dv0.transpose(0, 2, 1, 3).float32().numpy()
        elif layout_mode == "mixed":
            dq_got = dq0.transpose(0, 2, 1, 3).float32().numpy()
            dk_got = dk0.float32().numpy()
            dv_got = dv0.transpose(0, 2, 1, 3).float32().numpy()
        elif layout_mode in ("offset_aligned", "offset_misaligned"):
            pad = 8 if layout_mode == "offset_aligned" else 1
            dq_got = dq0[pad:].reshape((B, Hq, Sq, D)).float32().numpy()
            dk_got = dk0.float32().numpy()
            dv_got = dv0.float32().numpy()
        else:
            dq_got = dq0.float32().numpy()
            dk_got = dk0.float32().numpy()
            dv_got = dv0.float32().numpy()

        for arr in (o_got, dq_got, dk_got, dv_got):
            assert np.isfinite(arr).all()
        assert _err(o_got, ref_o) < 0.02
        assert _err(dq_got, ref_dq) < 0.025
        assert _err(dk_got, ref_dk) < 0.025
        assert _err(dv_got, ref_dv) < 0.025
        del q0, k0, v0, q, k, v, out, loss, dq0, dk0, dv0
        jt.gc()


def test_native_bf16_d64_large_logits_forward_and_backward(monkeypatch):
    """Regression for P1-1 (FMA overflow on large identical logits) & P1-2 (LSE absorption)."""
    _require_sm80()
    monkeypatch.setattr(cudnn_attn, "_library", lambda: None)
    calls = {"d64": 0}
    orig_d64 = flash_attn._bf16_mma_fa2_d64_forward_with_stats

    def _spy_d64(*args, **kwargs):
        calls["d64"] += 1
        return orig_d64(*args, **kwargs)

    monkeypatch.setattr(flash_attn, "_bf16_mma_fa2_d64_forward_with_stats", _spy_d64)
    monkeypatch.setattr(cudnn_attn, "_FA2_D64_FWD_STATS", [None])

    with jt.flag_scope(use_cuda=1):
        # P1-1: Q=K=12288, V=1, D=64, scale=1.0 -> exact output == 1.0, finite grads
        q1 = jt.full((1, 2, 64, 64), 12288.0, dtype="bfloat16").start_grad()
        k1 = jt.full((1, 2, 64, 64), 12288.0, dtype="bfloat16").start_grad()
        v1 = jt.ones((1, 2, 64, 64), dtype="bfloat16").start_grad()
        o1 = F.scaled_dot_product_attention(q1, k1, v1, is_causal=False, scale=1.0)
        dq1, dk1, dv1 = jt.grad(o1.sum(), [q1, k1, v1])
        jt.sync_all(True)
        assert calls["d64"] == 1
        o1_np, dv1_np = o1.float32().numpy(), dv1.float32().numpy()
        assert np.isfinite(o1_np).all() and np.allclose(o1_np, 1.0, atol=1e-2)
        assert np.isfinite(dq1.float32().numpy()).all()
        assert np.isfinite(dk1.float32().numpy()).all()
        assert np.isfinite(dv1_np).all() and np.allclose(dv1_np, 1.0, atol=2e-2)

        # Split-LSE & custom-scale rounding consistency: Q=K=4096, D=64, Skv=64 -> uniform p=1/64, dV == 1.0
        expected_calls = 1
        for sc_val in (0.125, 0.07, 0.09, 0.21):
            q2 = jt.full((1, 2, 64, 64), 4096.0, dtype="bfloat16").start_grad()
            k2 = jt.full((1, 2, 64, 64), 4096.0, dtype="bfloat16").start_grad()
            v2 = jt.ones((1, 2, 64, 64), dtype="bfloat16").start_grad()
            o2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=False, scale=sc_val)
            dq2, dk2, dv2 = jt.grad(o2.sum(), [q2, k2, v2])
            jt.sync_all(True)
            expected_calls += 1
            assert calls["d64"] == expected_calls
            o2_np, dv2_np = o2.float32().numpy(), dv2.float32().numpy()
            assert np.isfinite(o2_np).all() and np.allclose(o2_np, 1.0, atol=1e-2)
            assert np.isfinite(dq2.float32().numpy()).all()
            assert np.isfinite(dk2.float32().numpy()).all()
            assert np.isfinite(dv2_np).all()
            assert np.allclose(dv2_np, 1.0, atol=2e-2), (
                f"Custom scale {sc_val} split-LSE mismatch: mean dV={dv2_np.mean()}"
            )
            del q2, k2, v2, o2, dq2, dk2, dv2

        # Natural-logit centering near FLT_MAX: Q=0.125, K=0.375, D=64 -> dot=3.0,
        # natural score = +/-3e38 (finite) while 3e38 * log2(e) = 4.328e38 would overflow.
        for sc_huge in (1e38, -1e38):
            q3 = jt.full((1, 1, 64, 64), 0.125, dtype="bfloat16").start_grad()
            k3 = jt.full((1, 1, 64, 64), 0.375, dtype="bfloat16").start_grad()
            v3 = jt.ones((1, 1, 64, 64), dtype="bfloat16").start_grad()
            o3 = F.scaled_dot_product_attention(q3, k3, v3, is_causal=False, scale=sc_huge)
            dq3, dk3, dv3 = jt.grad(o3.sum(), [q3, k3, v3])
            jt.sync_all(True)
            expected_calls += 1
            assert calls["d64"] == expected_calls
            o3_np, dv3_np = o3.float32().numpy(), dv3.float32().numpy()
            assert np.isfinite(o3_np).all() and np.allclose(o3_np, 1.0, atol=1e-2)
            assert np.isfinite(dq3.float32().numpy()).all()
            assert np.isfinite(dk3.float32().numpy()).all()
            assert np.isfinite(dv3_np).all() and np.allclose(dv3_np, 1.0, atol=2e-2)
            del q3, k3, v3, o3, dq3, dk3, dv3

        # Mixed-sign near-FLT_MAX logits (+3e38 vs -3e38) so diff underflows to -inf cleanly -> p=0
        k_mix_np = np.full((1, 1, 64, 64), -0.375, dtype=np.float32)
        k_mix_np[:, :, :32, :] = 0.375
        q4 = jt.full((1, 1, 64, 64), 0.125, dtype="bfloat16").start_grad()
        k4 = jt.array(k_mix_np).bfloat16().start_grad()
        v4 = jt.ones((1, 1, 64, 64), dtype="bfloat16").start_grad()
        o4 = F.scaled_dot_product_attention(q4, k4, v4, is_causal=False, scale=1e38)
        dq4, dk4, dv4 = jt.grad(o4.sum(), [q4, k4, v4])
        jt.sync_all(True)
        expected_calls += 1
        assert calls["d64"] == expected_calls
        o4_np, dv4_np = o4.float32().numpy(), dv4.float32().numpy()
        assert np.isfinite(o4_np).all() and np.allclose(o4_np, 1.0, atol=1e-2)
        assert np.isfinite(dq4.float32().numpy()).all()
        assert np.isfinite(dk4.float32().numpy()).all()
        assert np.isfinite(dv4_np).all()
        assert np.allclose(dv4_np[:, :, :32, :], 2.0, atol=2e-2)
        assert np.allclose(dv4_np[:, :, 32:, :], 0.0, atol=1e-4)

        del q1, k1, v1, o1, dq1, dk1, dv1, q4, k4, v4, o4, dq4, dk4, dv4
        jt.gc()


def test_native_bf16_d64_stopped_kv_assign_lifetime(monkeypatch):
    """Regression for P1-3: rebinding stopped K after forward sync must not corrupt dQ."""
    _require_sm80()
    monkeypatch.setattr(cudnn_attn, "_library", lambda: None)
    with jt.flag_scope(use_cuda=1):
        rng = np.random.default_rng(77)
        q_np = (rng.standard_normal((2, 4, 64, 64)) * 0.5).astype(np.float32)
        k_np = (rng.standard_normal((2, 4, 64, 64)) * 0.5).astype(np.float32)
        v_np = (rng.standard_normal((2, 4, 64, 64)) * 0.5).astype(np.float32)
        do_np = (rng.standard_normal((2, 4, 64, 64)) * 0.5).astype(np.float32)

        q_ref = jt.array(q_np).bfloat16().start_grad()
        k_ref = jt.array(k_np).bfloat16().stop_grad()
        v_ref = jt.array(v_np).bfloat16().stop_grad()
        do = jt.array(do_np).bfloat16()
        o_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True)
        dq_ref, = jt.grad((o_ref * do).sum(), [q_ref])
        jt.sync_all(True)

        q = jt.array(q_np).bfloat16().start_grad()
        k = jt.array(k_np).bfloat16().stop_grad()
        v = jt.array(v_np).bfloat16().stop_grad()
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        jt.sync_all(True)
        # Rebind stopped K holder to completely different storage before backward
        k.assign(jt.full((2, 4, 64, 64), -3.0, dtype="bfloat16").stop_grad())
        dq, = jt.grad((o * do).sum(), [q])
        jt.sync_all(True)

        assert np.allclose(dq.float32().numpy(), dq_ref.float32().numpy(), atol=1e-4)
        del q_ref, k_ref, v_ref, o_ref, dq_ref, q, k, v, o, dq, do
        jt.gc()


def test_native_bf16_d64_refusals_and_step_capture_determinism(monkeypatch):
    """Regression for P1-4 (real CUDA graph recording) & P1-5 (determinism guard across replay)."""
    _require_sm80()
    monkeypatch.setattr(cudnn_attn, "_library", lambda: None)
    with jt.flag_scope(use_cuda=1):
        orig_det = jt.core.backend_deterministic_algorithms_enabled()
        try:
            q = jt.randn((2, 4, 128, 64)).bfloat16().start_grad()
            k = jt.randn((2, 4, 128, 64)).bfloat16().start_grad()
            v = jt.randn((2, 4, 128, 64)).bfloat16().start_grad()

            # Deterministic mode declines native FA2
            jt.core.backend_set_deterministic_algorithms(True)
            jt_attn.LAST_FUSED_KERNEL[0] = None
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            dq, dk, dv = jt.grad(out.sum(), [q, k, v])
            jt.sync_all(True)
            assert jt_attn.LAST_FUSED_KERNEL[0] is None
            assert np.isfinite(dq.float32().numpy()).all()
            jt.core.backend_set_deterministic_algorithms(False)

            # Dropout declines native FA2
            jt_attn.LAST_FUSED_KERNEL[0] = None
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1, is_causal=True)
            dq, = jt.grad(out.sum(), [q])
            jt.sync_all(True)
            assert jt_attn.LAST_FUSED_KERNEL[0] is None
            assert np.isfinite(dq.float32().numpy()).all()

            # CUDA Graph recording & changing-input numerical match vs eager
            from jittor._runtime.step_capture import capture_step
            rng = np.random.default_rng(99)
            w_init = (rng.standard_normal((64, 64)) * 0.1).astype(np.float32)
            xs = [jt.array((rng.standard_normal((2, 128, 4, 64)) * 0.5).astype(np.float32)).bfloat16()
                  for _ in range(6)]

            w_eager = jt.array(w_init).bfloat16()
            w_cap = jt.array(w_init).bfloat16()

            def make_step(w_var):
                def step(x):
                    q1 = jt.matmul(x, w_var).transpose(0, 2, 1, 3)
                    k1 = (x * 0.9).transpose(0, 2, 1, 3)
                    v1 = (x * 1.1).transpose(0, 2, 1, 3)
                    y = F.scaled_dot_product_attention(q1, k1, v1, is_causal=True)
                    gw, = jt.grad(y.sum(), [w_var])
                    w_var.update(w_var - gw * 1e-4)
                    return y.sum()
                return step

            eager_step = make_step(w_eager)
            captured = capture_step(make_step(w_cap), record_delay=0)
            for x in xs:
                ve = float(eager_step(x).item())
                vc = float(captured(x).item())
                jt.sync_all(True)
                assert abs(ve - vc) < max(5e-2, abs(ve) * 2e-2)
            assert captured.refused is None
            assert captured.stats["graph"] > 0
            assert np.allclose(w_cap.float32().numpy(), w_eager.float32().numpy(), atol=5e-2)

            # P1-5 / P2-2: toggling deterministic mode mid-replay invalidates the stale
            # CUDA graph (graph replay count must NOT increase; capture/eager must advance)
            # and matches eager deterministic output numerically.
            stats_before = dict(captured.stats)
            jt.core.backend_set_deterministic_algorithms(True)
            jt_attn.LAST_FUSED_KERNEL[0] = None
            val_eager_det = float(eager_step(xs[0]).item())
            val_det = float(captured(xs[0]).item())
            jt.sync_all(True)
            assert np.isfinite(val_det)
            assert abs(val_det - val_eager_det) < max(5e-2, abs(val_eager_det) * 2e-2)
            assert captured.stats["graph"] == stats_before["graph"], (
                f"Stale CUDA graph replayed across determinism toggle: "
                f"before={stats_before}, after={captured.stats}"
            )
            assert (
                captured.stats.get("eager", 0) > stats_before.get("eager", 0)
                or captured.stats.get("captured", 0) > stats_before.get("captured", 0)
                or captured.stats.get("warm", 0) > stats_before.get("warm", 0)
            ), f"Expected recapture or eager fallback after toggle: before={stats_before}, after={captured.stats}"
            assert jt_attn.LAST_FUSED_KERNEL[0] is None
            del q, k, v, out, dq, dk, dv, w_eager, w_cap, xs, captured
            jt.gc()
        finally:
            jt.core.backend_set_deterministic_algorithms(orig_det)


def test_native_fa2_admission_predicate_boundaries(monkeypatch):
    """Pure host boundary checks for _native_fa2_bf16_d64_train_supported (P2-3)."""
    monkeypatch.setattr(cudnn_attn, "_fa2_sm80_available", lambda dev=None: True)
    monkeypatch.setattr(cudnn_attn, "_fa2_ampere_ada_available", lambda dev=None: True)
    fn = cudnn_attn._native_fa2_bf16_d64_train_supported
    assert fn(64, True, 0, 2, 8, 128, 8, 128, 0.125, has_cudnn=False)
    assert fn(64, True, 0, 1, 1, 64, 1, 64, 1e38, has_cudnn=False)
    assert not fn(64, True, 0, 1, 1, 64, 1, 64, 3e38, has_cudnn=False)  # aligned with cold route
    assert not fn(64, True, 0, 2, 8, 128, 8, 1, 0.125, has_cudnn=False)  # skv == 1
    assert not fn(64, False, 0, 2, 8, 128, 8, 128, 0.125, has_cudnn=False)  # fp16
    assert not fn(64, True, 0, 2, 8, 128, 8, 128, float("nan"), has_cudnn=False)
    assert not fn(64, True, 0, 2, 8, 128, 8, 128, float("inf"), has_cudnn=False)
    assert not fn(64, True, 0, 1, 1, 65536 * 64, 1, 64, 0.125, has_cudnn=False)  # grid.y > 65535
    assert not fn(64, True, 0, 16, 16, 65536, 16, 64, 0.125, has_cudnn=False)  # numel >= 2^30
    assert not fn(64, True, 0, 2, 8, 128, 8, 128, 0.125, bias=object(), has_cudnn=False)
    assert not fn(128, True, 0, 4, 16, 256, 16, 256, 0.088, has_cudnn=False)  # D=128 out of scope


def test_rounded_attention_saved_versions_not_overwritten(monkeypatch):
    """Regression for P1-4: _CudnnAttention.execute must not clobber _CudnnRoundedAttention._saved_versions."""
    q = jt.zeros((1, 2, 8, 16), dtype="bfloat16").start_grad()
    k = jt.zeros((1, 2, 8, 16), dtype="bfloat16").stop_grad()
    v = jt.zeros((1, 2, 8, 16), dtype="bfloat16").stop_grad()

    def _fake_forward(qf, kf, vf, *args, **kwargs):
        return qf._alias(), jt.zeros((1, 2, 8, 1), dtype="float32")

    monkeypatch.setattr(cudnn_attn, "_forward", _fake_forward)
    ctx = cudnn_attn._CudnnRoundedAttention()
    logical_guards = cudnn_attn._input_guards(q, k, v)
    ctx._saved_versions = logical_guards
    ctx.inputs = (q._alias(), k._alias(), v._alias())
    ctx.execute(q, k, v, None, 0.25, False, 0)
    assert ctx._saved_versions is logical_guards
    assert hasattr(ctx, "_physical_versions") and ctx._physical_versions is not logical_guards
    assert logical_guards[1][0]() is k
    del q, k, v, ctx, logical_guards
    jt.gc()


def test_native_bf16_d64_stopped_kv_inplace_mutation_rejected(monkeypatch):
    """Regression for P1-1: same-storage or alias in-place mutation of stopped K/V must raise."""
    _require_sm80()
    monkeypatch.setattr(cudnn_attn, "_library", lambda: None)
    with jt.flag_scope(use_cuda=1):
        kv_np = np.zeros((1, 1, 2, 64), dtype=np.float32)
        kv_np[0, 0, 0, 0] = 1.0
        kv_np[0, 0, 1, 0] = -1.0

        # 1. Same-holder contiguous in-place _copy_into on stopped K
        q = jt.zeros((1, 1, 2, 64), dtype="bfloat16").start_grad()
        k = jt.array(kv_np).bfloat16().stop_grad()
        v = jt.array(kv_np).bfloat16().stop_grad()
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        jt.sync_all(True)
        with jt.no_grad():
            k._copy_into(jt.zeros((1, 1, 2, 64), dtype="bfloat16"))
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            jt.grad(out.sum(), [q])
        del q, k, v, out

        # 2. Alias in-place _copy_into on stopped V (even after original holder is deleted)
        q2 = jt.zeros((1, 1, 2, 64), dtype="bfloat16").start_grad()
        k2 = jt.array(kv_np).bfloat16().stop_grad()
        v2 = jt.array(kv_np).bfloat16().stop_grad()
        v2_alias = v2._alias()
        out2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=False)
        jt.sync_all(True)
        del v2
        with jt.no_grad():
            v2_alias._copy_into(jt.zeros((1, 1, 2, 64), dtype="bfloat16"))
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            jt.grad(out2.sum(), [q2])
        del q2, k2, v2_alias, out2

        # 3. BSHD physical holder mutated in-place after forward through transposed view
        kv_bshd = np.transpose(kv_np, (0, 2, 1, 3)).copy()
        q3 = jt.zeros((1, 2, 1, 64), dtype="bfloat16").start_grad()
        k3_phys = jt.array(kv_bshd).bfloat16().stop_grad()
        v3_phys = jt.array(kv_bshd).bfloat16().stop_grad()
        out3 = F.scaled_dot_product_attention(
            q3.transpose(0, 2, 1, 3), k3_phys.transpose(0, 2, 1, 3),
            v3_phys.transpose(0, 2, 1, 3), is_causal=False,
        )
        jt.sync_all(True)
        with jt.no_grad():
            k3_phys._copy_into(jt.zeros((1, 2, 1, 64), dtype="bfloat16"))
        with pytest.raises(RuntimeError, match="modified by an inplace operation"):
            jt.grad(out3.sum(), [q3])
        del q3, k3_phys, v3_phys, out3
        jt.gc()


def test_packed_qkv_root_traversal_skipped_without_cudnn(monkeypatch):
    """When cuDNN is absent, native BF16 D=64 SDPA must not waste host time
    traversing the graph for a cuDNN-only packed-QKV root."""
    _require_sm80()
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca

    with jt.flag_scope(use_cuda=1):
        qkv = jt.randn((2, 256, 3, 4, 64), dtype="float32").bfloat16().start_grad()
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        calls = [0]

        def fail_if_called(*args, **kwargs):
            calls[0] += 1
            raise AssertionError("_packed_qkv_root_for_training should not run without cuDNN")

        monkeypatch.setattr(ca, "_library", lambda: None)
        monkeypatch.setattr(ca, "_packed_qkv_root_for_training", fail_if_called)
        out = ca._cudnn_fused_attention(q, k, v, is_causal=True)
        assert out is not None
        (dqkv,) = jt.grad(out.float32().sum(), [qkv])
        dqkv.sync(True)
        assert calls[0] == 0
