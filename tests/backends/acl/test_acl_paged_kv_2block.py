"""Executable Ascend ACL regression tests for 2-block 5D paged KV caches and FP8 NaN."""

import numpy as np
import pytest

import jittor as jt
from _helpers import capability
from jittor.backends.acl.inference import _build_fp8_e4m3fn_lut


def test_fp8_e4m3fn_lut_nan_and_extrema():
    lut = _build_fp8_e4m3fn_lut()
    nan_indices = [int(i) for i in range(256) if np.isnan(lut[i])]
    assert nan_indices == [0x7F, 0xFF]
    assert lut[0x00] == 0.0 and lut[0x80] == 0.0
    assert lut[0x38] == 1.0 and lut[0x7E] == 448.0 and lut[0xFE] == -448.0


def test_acl_2block_5d_paged_kv_sentinel_layouts():
    capability.require_accelerator("acl")
    from jittor.backends.acl.kernels.kv_cache import _paged_attention_decode_acl
    from jittor.backends.acl.kernels.ops.flashattention_op import (
        FusedInferAttentionACL,
        PagedIncreFlashAttentionACL,
    )

    with jt.flag_scope(use_cuda=1, backend_fallback="error"), jt.no_grad():
        rng = np.random.default_rng(19042)
        B, Hq, Hkv, BS, NB, D = 1, 8, 2, 128, 2, 128
        seq_len = 192
        scale = float(D ** -0.5)

        q_f32 = rng.standard_normal((B, Hq, 1, D)).astype(np.float32) * 0.5
        # Distinct per-block sentinel distributions so swapping K/V or blocks fails loudly.
        k_f32 = np.empty((NB, BS, Hkv, D), dtype=np.float32)
        v_f32 = np.empty((NB, BS, Hkv, D), dtype=np.float32)
        k_f32[0] = (0.30 + 0.10 * rng.standard_normal((BS, Hkv, D))).astype(np.float32)
        k_f32[1] = (-0.30 + 0.10 * rng.standard_normal((BS, Hkv, D))).astype(np.float32)
        v_f32[0] = (1.50 + 0.10 * rng.standard_normal((BS, Hkv, D))).astype(np.float32)
        v_f32[1] = (-1.50 + 0.10 * rng.standard_normal((BS, Hkv, D))).astype(np.float32)

        # Quantize to bfloat16 via Jittor so reference uses the exact BF16 inputs.
        q_4d = jt.array(q_f32).cast("bfloat16")
        q_3d = q_4d.reshape(B, Hq, D)
        kv_ax0 = jt.array(np.stack([k_f32, v_f32], axis=0)).cast("bfloat16")  # [2, NB=2, BS, Hkv, D]
        kv_ax1 = jt.array(np.stack([k_f32, v_f32], axis=1)).cast("bfloat16")  # [NB=2, 2, BS, Hkv, D]
        bt = jt.array(np.array([[0, 1]], dtype=np.int32))

        q_ref = q_4d.cast("float32").numpy()[0, :, 0, :]
        k_ref = kv_ax0.cast("float32").numpy()[0].reshape(NB * BS, Hkv, D)[:seq_len]
        v_ref = kv_ax0.cast("float32").numpy()[1].reshape(NB * BS, Hkv, D)[:seq_len]
        k_rep = np.repeat(k_ref, Hq // Hkv, axis=1)
        v_rep = np.repeat(v_ref, Hq // Hkv, axis=1)
        scores = np.einsum("hd,shd->hs", q_ref, k_rep) * scale
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
        ref = np.einsum("hs,shd->hd", probs, v_rep)

        out_dec = _paged_attention_decode_acl(q_3d, kv_ax1, bt, scale, [seq_len])
        assert out_dec is not None, "_paged_attention_decode_acl declined eligible BF16 BS=128 2-block cache"
        out_dec_np = out_dec.cast("float32").numpy()

        out_ifa0 = PagedIncreFlashAttentionACL(
            Hq, Hkv, BS, scale, [seq_len], layout="BNSD", kv_axis=0
        )(q_4d, kv_ax0, bt).cast("float32").numpy()
        out_ifa1 = PagedIncreFlashAttentionACL(
            Hq, Hkv, BS, scale, [seq_len], layout="BNSD", kv_axis=1
        )(q_4d, kv_ax1, bt).cast("float32").numpy()
        out_fia0 = FusedInferAttentionACL(
            Hq, Hkv, scale, layout="BNSD", block_size=BS,
            actual_seq_lengths=[1], actual_seq_lengths_kv=[seq_len], kv_axis=0
        )(q_4d, kv_ax0, block_table=bt).cast("float32").numpy()
        out_fia1 = FusedInferAttentionACL(
            Hq, Hkv, scale, layout="BNSD", block_size=BS,
            actual_seq_lengths=[1], actual_seq_lengths_kv=[seq_len], kv_axis=1
        )(q_4d, kv_ax1, block_table=bt).cast("float32").numpy()

        np.testing.assert_allclose(out_ifa0, out_ifa1, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(out_fia0, out_fia1, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(out_dec_np[0], ref, atol=3e-2, rtol=3e-2)
        np.testing.assert_allclose(out_ifa0[0, :, 0, :], ref, atol=3e-2, rtol=3e-2)
        np.testing.assert_allclose(out_fia0[0, :, 0, :], ref, atol=3e-2, rtol=3e-2)

        # Ambiguous default kv_axis=None must reject [2, 2, BS, Hkv, D].
        with pytest.raises(RuntimeError, match="Ambiguous or invalid 5D paged kv_cache shape"):
            FusedInferAttentionACL(
                Hq, Hkv, scale, layout="BNSD", block_size=BS,
                actual_seq_lengths=[1], actual_seq_lengths_kv=[seq_len]
            )(q_4d, kv_ax0, block_table=bt).sync()
