"""Ascend 910B VLM / Vision core operator tests (Conv3d patch GEMM, Varlen Attention, ViT RoPE, CPU resize)."""

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.dispatch import dispatch_context
from jittor.backends.acl.kernels._soc import soc_name


def _require_910b():
    if not getattr(jt.compiler, "has_acl", False) or not soc_name().startswith("Ascend910B"):
        pytest.skip("Ascend 910B device required")


def test_conv3d_single_patch_gemm_910b():
    _require_910b()
    rng = np.random.default_rng(101)
    x_np = rng.standard_normal((1536, 3, 2, 16, 16)).astype(np.float32) * 0.1
    w_np = rng.standard_normal((1152, 3, 2, 16, 16)).astype(np.float32) * 0.02
    ref = (x_np.reshape(1536, -1) @ w_np.reshape(1152, -1).T).reshape(1536, 1152, 1, 1, 1)
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        orig_mm = jt.nn.matmul_transpose
        gemm_hits = []
        def _spy_mm(*a, **kw):
            gemm_hits.append((tuple(a[0].shape), tuple(a[1].shape)))
            return orig_mm(*a, **kw)
        jt.nn.matmul_transpose = _spy_mm
        try:
            for dt, atol in (("bfloat16", 3e-2), ("float16", 1e-2)):
                x = jt.array(x_np).cast(dt)
                w = jt.array(w_np).cast(dt)
                y = jt.nn.conv3d(x, w, stride=(2, 16, 16), padding=(0, 0, 0))
                jt.sync_all(True)
                assert dispatch_context(y).backend == "acl"
                y_np = y.float32().numpy()
                assert y_np.shape == ref.shape
                assert np.isfinite(y_np).all()
                assert np.max(np.abs(y_np - ref)) < atol
            assert gemm_hits == [((1536, 1536), (1152, 1536)), ((1536, 1536), (1152, 1536))]
        finally:
            jt.nn.matmul_transpose = orig_mm


def test_acl_varlen_attention_vit_d72_and_video():
    _require_910b()
    from jittor.kernels import acl_varlen_attention, has_acl_varlen_attention
    assert has_acl_varlen_attention()
    rng = np.random.default_rng(202)
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        for name, cu_q, cu_k, hq, hk, d in [
            ("1img_d72", [0, 128], [0, 128], 8, 8, 72),
            ("4img_d72", [0, 64, 128, 192, 256], [0, 64, 128, 192, 256], 8, 8, 72),
            ("video_8f_d72", [0, 32, 64, 96, 128, 160, 192, 224, 256], [0, 32, 64, 96, 128, 160, 192, 224, 256], 8, 8, 72),
            ("gqa_unequal_d72", [0, 17, 41], [0, 23, 67], 8, 2, 72),
            ("2img_d64", [0, 64, 160], [0, 64, 160], 8, 8, 64),
            ("2img_d128", [0, 64, 160], [0, 64, 160], 8, 8, 128),
        ]:
            tq, tk = cu_q[-1], cu_k[-1]
            # Strong Q/K scale (1.5) creates sharp, non-uniform softmax weights that
            # fail if attention weights, segment boundaries, or scale are wrong.
            q_raw = (rng.standard_normal((tq, hq, d)) * 1.5).astype(np.float32)
            k_raw = (rng.standard_normal((tk, hk, d)) * 1.5).astype(np.float32)
            v_raw = (rng.standard_normal((tk, hk, d)) * 1.0).astype(np.float32)
            q = jt.array(q_raw).bfloat16()
            k = jt.array(k_raw).bfloat16()
            v = jt.array(v_raw).bfloat16()
            # Build reference from quantized BF16 inputs
            q_np = q.float32().numpy()
            k_np = k.float32().numpy()
            v_np = v.float32().numpy()
            out = acl_varlen_attention(q, k, v, cu_q, cu_k)
            jt.sync_all(True)
            assert dispatch_context(out).backend == "acl", name
            out_np = out.float32().numpy()
            assert out_np.shape == (tq, hq, d), name
            assert np.isfinite(out_np).all(), name
            scale = d ** -0.5
            reps = hq // hk
            for i in range(len(cu_q) - 1):
                sq0, sq1 = cu_q[i], cu_q[i + 1]
                sk0, sk1 = cu_k[i], cu_k[i + 1]
                qs = q_np[sq0:sq1].transpose(1, 0, 2)
                ks = np.repeat(k_np[sk0:sk1], reps, axis=1).transpose(1, 0, 2)
                vs = np.repeat(v_np[sk0:sk1], reps, axis=1).transpose(1, 0, 2)
                logits = np.matmul(qs, ks.transpose(0, 2, 1)) * scale
                logits -= logits.max(axis=-1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=-1, keepdims=True)
                ref = np.matmul(probs, vs).transpose(1, 0, 2)
                # Verify uniform-average V baseline would fail decisively (> 0.2 error)
                v_mean = vs.mean(axis=1, keepdims=True).transpose(1, 0, 2)
                assert np.max(np.abs(ref - v_mean)) > 0.2, name
                assert np.max(np.abs(out_np[sq0:sq1] - ref)) < 3e-2, f"{name} seg {i}"

        # Wrong-scale control: scale=128**-0.5 must diverge noticeably from d=72**-0.5
        q_s = jt.array((rng.standard_normal((64, 4, 72)) * 1.5).astype(np.float32)).bfloat16()
        k_s = jt.array((rng.standard_normal((64, 4, 72)) * 1.5).astype(np.float32)).bfloat16()
        v_s = jt.array((rng.standard_normal((64, 4, 72)) * 1.0).astype(np.float32)).bfloat16()
        out_exact = acl_varlen_attention(q_s, k_s, v_s, [0, 64], [0, 64]).float32().numpy()
        out_wrong = acl_varlen_attention(q_s, k_s, v_s, [0, 64], [0, 64], scale=128 ** -0.5).float32().numpy()
        assert np.max(np.abs(out_exact - out_wrong)) > 0.05

        # Invalid cu_seqlens / non-int / scale must raise ValueError
        q = jt.randn((16, 4, 72)).bfloat16()
        with pytest.raises(ValueError):
            acl_varlen_attention(q, q, q, [0, 8, 8, 16], [0, 8, 8, 16])
        with pytest.raises(ValueError):
            acl_varlen_attention(q, q, q, [0, 12], [0, 12])
        with pytest.raises(ValueError):
            acl_varlen_attention(q, q, q, [0, 2.9, 16], [0, 2.9, 16])
        with pytest.raises(ValueError):
            acl_varlen_attention(q, q, q, [0, 16], [0, 16], scale=0.0)
        with pytest.raises(ValueError):
            acl_varlen_attention(q, q, q, [0, 16], [0, 16], scale=float("nan"))


def test_acl_apply_rotary_emb_d72_and_pad128():
    _require_910b()
    from jittor.kernels import acl_apply_rotary_emb, has_acl_apply_rotary_emb
    assert has_acl_apply_rotary_emb()
    rng = np.random.default_rng(303)
    with jt.flag_scope(use_cuda=1), jt.no_grad():
        for dt, atol in (("bfloat16", 2e-2), ("float16", 5e-3)):
            for b, s, h, d, r, pad_to in [
                (1, 1536, 8, 72, 72, 0),
                (1, 1536, 8, 72, 72, 128),
                (2, 37, 5, 72, 36, 0),
                (1, 19, 3, 72, 36, 128),
                (2, 13, 64, 72, 72, 128),
                (1, 9, 4, 128, 128, 0),
            ]:
                half = r // 2
                x_np = (rng.standard_normal((b, s, h, d)) * 0.5).astype(np.float32)
                ang = rng.uniform(-3.14, 3.14, size=(s, half)).astype(np.float32)
                c_np, s_np = np.cos(ang), np.sin(ang)
                x = jt.array(x_np).cast(dt)
                c = jt.array(c_np).cast(dt)
                sn = jt.array(s_np).cast(dt)
                out = acl_apply_rotary_emb(x, c, sn, pad_to=pad_to)
                jt.sync_all(True)
                assert dispatch_context(out).backend == "acl"
                out_np = out.float32().numpy()
                out_d = pad_to if pad_to > d else d
                assert out_np.shape == (b, s, h, out_d)
                assert np.isfinite(out_np).all()
                x0 = x_np[..., :half]
                x1 = x_np[..., half:r]
                ref0 = x0 * c_np[None, :, None, :] - x1 * s_np[None, :, None, :]
                ref1 = x1 * c_np[None, :, None, :] + x0 * s_np[None, :, None, :]
                ref = np.concatenate([ref0, ref1, x_np[..., r:]], axis=-1)
                assert np.max(np.abs(out_np[..., :d] - ref)) < atol
                if pad_to > d:
                    assert np.all(out_np[..., d:] == 0.0)


def test_cpu_interpolation_under_active_acl():
    _require_910b()
    from jittor._core.var import _get_scope_core_funcs

    with jt.flag_scope(use_cuda=1):
        _, set_p, reset_p, set_c, restore_c, _, _ = _get_scope_core_funcs()
        tok = set_p(0, 0)
        prev_c = set_c(0, 0)
        try:
            img_cpu = jt.array(np.arange(1 * 3 * 8 * 8, dtype=np.float32).reshape(1, 3, 8, 8))
        finally:
            try:
                restore_c(prev_c)
            finally:
                reset_p(tok)
        assert dispatch_context(img_cpu).backend == "cpu"
        # Must stay on CPU and never crash with cpu vs acl:0 device mismatch!
        out_bil = jt.nn.interpolate(img_cpu, size=(16, 16), mode="bilinear", align_corners=False)
        out_bic = jt.nn.interpolate(img_cpu, size=(12, 12), mode="bicubic", align_corners=False)
        out_area = jt.nn.interpolate(img_cpu, size=(4, 4), mode="area")
        assert dispatch_context(out_bil).backend == "cpu"
        assert dispatch_context(out_bic).backend == "cpu"
        assert dispatch_context(out_area).backend == "cpu"
        assert tuple(out_bil.shape) == (1, 3, 16, 16)
        assert tuple(out_bic.shape) == (1, 3, 12, 12)
        assert tuple(out_area.shape) == (1, 3, 4, 4)
        assert np.isfinite(out_bil.numpy()).all()
        assert np.isfinite(out_bic.numpy()).all()
        assert np.isfinite(out_area.numpy()).all()
