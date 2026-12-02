"""Wave 51B CogVideoX parity & EVA02 FP16 fused-RoPE attention regression tests:
- StepCapture clearing transient PackedLinears `_jt_packed_4d_views` caches so
  peeled 4D reshape views cannot leak as unkept pending sinks and cause
  `jt.sync_all()` to re-execute kept graphs under `keep_graph=0` (and corrupt
  folded constants under `reuse_dying_inputs`).
- Auto-flush-safe `_inputs()` & `var_ptr`-based cycle guards in BF16 FA2,
  RMSNorm, and FP16 short/low-BH attention view-root resolution.
- Strided-slice adjacent-pair RoPE tagging (`stack([-x[..., 1::2], x[..., ::2]], -1)`)
  and fused prefix-passthrough + interleaved-RoPE low-BH FP16 MMA FA2 (`d=64`).
- Captured small-M FP16 biased linear tuning (`rows * cin * cout >= 2^23`).
"""

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks


def _wave51_apply_rot_embed_cat(x, emb):
    sin_emb, cos_emb = emb.tensor_split(2, -1)
    rot_x = torch.stack([-x[..., 1::2], x[..., ::2]], -1).reshape(x.shape)
    return x * cos_emb + rot_x * sin_emb


def _wave51_ref_interleaved_rope_np(x_np, cos_np, sin_np):
    x32 = x_np.astype(np.float32)
    c32 = cos_np.astype(np.float32)
    s32 = sin_np.astype(np.float32)
    rot = np.stack((-x32[..., 1::2], x32[..., ::2]), axis=-1).reshape(x32.shape)
    return x32 * c32 + rot * s32


def _wave51_ref_sdpa_np(q_np, k_np, v_np, is_causal=False):
    q64 = q_np.astype(np.float64)
    k64 = k_np.astype(np.float64)
    v64 = v_np.astype(np.float64)
    scale = 1.0 / np.sqrt(float(q64.shape[-1]))
    logits = np.einsum("bhqd,bhkd->bhqk", q64, k64) * scale
    if is_causal:
        lq, lk = logits.shape[-2], logits.shape[-1]
        logits = np.where(np.triu(np.ones((lq, lk), dtype=bool), k=1), -np.inf, logits)
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    weights = np.exp(shifted)
    weights /= np.sum(weights, axis=-1, keepdims=True)
    return np.einsum("bhqk,bhkd->bhqd", weights, v64).astype(np.float32)


@pytest.mark.cuda
def test_step_capture_packed_qkv_folded_constant_no_sync_all_corruption():
    """Reproduces the CogVideoX capture-only parity divergence:
    a folded constant (>= 256 KiB) added to activations before a PackedLinears
    Q/K/V projection whose V slice is peeled past `_jt_packed_4d_views` by
    BF16 FA2 must not leak an unkept pending 4D reshape sink into `jt.sync_all()`.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    class _MiniCogBlock(nn.Module):
        def __init__(self, seq=1088, dim=1024, heads=16):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.pos_base = nn.Parameter(torch.randn(1, seq, dim) * 0.1)
            self.to_q = nn.Linear(dim, dim, bias=True)
            self.to_k = nn.Linear(dim, dim, bias=True)
            self.to_v = nn.Linear(dim, dim, bias=True)
            self.norm_q = nn.LayerNorm(self.head_dim)
            self.norm_k = nn.LayerNorm(self.head_dim)
            self.to_out = nn.Linear(dim, dim, bias=True)

        def forward(self, x):
            # Dynamic pure subgraph over a guarded leaf -> folded by _fold_graph_constants
            pos = (torch.sin(self.pos_base) + torch.cos(self.pos_base)).to(x.dtype)
            h = x + pos
            b, s, d = h.shape
            q = self.to_q(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
            k = self.to_k(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
            v = self.to_v(h).view(b, s, self.heads, self.head_dim).transpose(1, 2)
            q = self.norm_q(q)
            k = self.norm_k(k)
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
            out = out.transpose(1, 2).reshape(b, s, d)
            return self.to_out(out) + h

    torch.manual_seed(5101)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        mod = _MiniCogBlock().to(device="cuda", dtype=torch.bfloat16).eval()
        x = (torch.randn(1, 1088, 1024, device="cuda", dtype=torch.bfloat16) * 0.5)
        x_alt = (torch.randn(1, 1088, 1024, device="cuda", dtype=torch.bfloat16) * 0.5)
        jt.sync_all(True)

        ref = mod(x).float().cpu().numpy()
        ref_alt = mod(x_alt).float().cpu().numpy()
        ref_diff = float(np.abs(ref - ref_alt).max())
        assert ref_diff > 0.5
        jt.sync_all(True)

        # reuse_dying_inputs=2 enforces the internal invariant that no input
        # taken over by reuse stays resident (would crash on folded `pos` if
        # `jt.sync_all()` swept a leaked `_jt_packed_4d_views` sink).
        with jt.flag_scope(reuse_dying_inputs=2):
            compiled = torch.compile(lambda: mod(x), mode="reduce-overhead", dynamic=False)
            try:
                for it in range(6):
                    out = compiled()
                    jt.sync_all(True)
                    got = out.float().cpu().numpy()
                    max_abs = float(np.abs(ref - got).max())
                    cos = float(
                        np.dot(ref.ravel(), got.ravel())
                        / (np.linalg.norm(ref.ravel()) * np.linalg.norm(got.ravel()) + 1e-12)
                    )
                    assert max_abs < 0.05, f"it={it} diverged: max_abs={max_abs}, cos={cos}"
                    assert cos > 0.999, f"it={it} low cos={cos}"
                assert compiled.stats["graph"] >= 1

                # Verify in-place input mutation flows through CUDA Graph replay.
                x.copy_(x_alt)
                jt.sync_all(True)
                got_alt = compiled().float().cpu().numpy()
                jt.sync_all(True)
                max_abs_alt = float(np.abs(ref_alt - got_alt).max())
                cos_alt = float(
                    np.dot(ref_alt.ravel(), got_alt.ravel())
                    / (np.linalg.norm(ref_alt.ravel()) * np.linalg.norm(got_alt.ravel()) + 1e-12)
                )
                assert max_abs_alt < 0.05, f"mutated max_abs={max_abs_alt}"
                assert cos_alt > 0.999, f"mutated cos={cos_alt}"
                assert float(np.abs(ref - got_alt).max()) > 0.5 * ref_diff
            finally:
                compiled.invalidate()


@pytest.mark.cuda
def test_interleaved_rope_strided_slice_tagging_and_lookup():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from jittor.compat.torch.installers.tensor.interleaved_rope import (
        is_interleaved_rotate_of,
    )

    with torch.no_grad():
        x = torch.randn(1, 3, 64, 64, device="cuda", dtype=torch.float16)
        other = torch.randn(1, 3, 64, 64, device="cuda", dtype=torch.float16)
        jt.sync_all(True)

        # Direct strided-slice pattern (EVA02 / timm `rot(x)`).
        rot_strided = torch.stack([-x[..., 1::2], x[..., ::2]], -1).reshape(x.shape)
        assert is_interleaved_rotate_of(rot_strided, x)
        assert not is_interleaved_rotate_of(rot_strided, other)

        # Reshape-then-stack pattern.
        packed = x.reshape(1, 3, 64, 32, 2)
        rot_packed = torch.stack([-packed[..., 1], packed[..., 0]], -1).reshape(x.shape)
        assert is_interleaved_rotate_of(rot_packed, x)
        assert not is_interleaved_rotate_of(rot_packed, other)
        jt.sync([rot_strided, rot_packed])


@pytest.mark.cuda
@pytest.mark.parametrize(
    "b,h,seq,npt,is_causal,cs_dtype",
    [
        (1, 3, 257, 1, False, torch.float16),
        (1, 3, 128, 0, False, torch.float16),
        (1, 4, 196, 4, False, torch.float32),
        (1, 3, 128, 1, True, torch.float16),
    ],
)
def test_lowbh_fp16_fused_prefix_interleaved_rope_attention(
    b, h, seq, npt, is_causal, cs_dtype
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from jittor.backends.cuda.kernels.nn.short_attention_cuda import (
        _peel_prefix_interleaved_rope_4d,
    )

    rng = np.random.default_rng(5102 + seq + npt + int(is_causal))
    d = 64
    c = h * d
    rot_len = seq - npt
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0), forbid_backend_fallbacks():
        qkv_lin = nn.Linear(c, 3 * c, bias=True).to(device="cuda", dtype=torch.float16)
        x = torch.tensor(rng.normal(scale=0.5, size=(b, seq, c)), dtype=torch.float16, device="cuda")
        x_alt = torch.tensor(rng.normal(scale=0.5, size=(b, seq, c)), dtype=torch.float16, device="cuda")
        angles = rng.uniform(-np.pi, np.pi, size=(rot_len, d // 2)).astype(np.float32)
        sin_np = np.repeat(np.sin(angles), 2, axis=-1)
        cos_np = np.repeat(np.cos(angles), 2, axis=-1)
        emb_np = np.concatenate([sin_np, cos_np], axis=-1)
        emb = torch.tensor(emb_np, dtype=cs_dtype, device="cuda")
        jt.sync_all(True)

        def _build_qkv(inp):
            qkv = qkv_lin(inp).reshape(b, seq, 3, h, d).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            if npt > 0:
                q_rot = torch.cat([q[:, :, :npt, :], _wave51_apply_rot_embed_cat(q[:, :, npt:, :], emb).to(torch.float16)], dim=2)
                k_rot = torch.cat([k[:, :, :npt, :], _wave51_apply_rot_embed_cat(k[:, :, npt:, :], emb).to(torch.float16)], dim=2)
            else:
                q_rot = _wave51_apply_rot_embed_cat(q, emb).to(torch.float16)
                k_rot = _wave51_apply_rot_embed_cat(k, emb).to(torch.float16)
            return q_rot, k_rot, v

        # Confirm peeling succeeds on Q and K before SDPA executes them.
        q_chk, k_chk, _ = _build_qkv(x)
        assert _peel_prefix_interleaved_rope_4d(q_chk) is not None
        assert _peel_prefix_interleaved_rope_4d(k_chk) is not None

        def step():
            q_r, k_r, v = _build_qkv(x)
            out = F.scaled_dot_product_attention(q_r, k_r, v, dropout_p=0.0, is_causal=is_causal)
            return out.transpose(1, 2).reshape(b, seq, c)

        def ref_np(inp):
            qkv = qkv_lin(inp).reshape(b, seq, 3, h, d).permute(2, 0, 3, 1, 4)
            q_np = qkv[0].float().cpu().numpy()
            k_np = qkv[1].float().cpu().numpy()
            v_np = qkv[2].float().cpu().numpy()
            if npt > 0:
                q_np = np.concatenate([
                    q_np[:, :, :npt, :],
                    _wave51_ref_interleaved_rope_np(q_np[:, :, npt:, :], cos_np, sin_np),
                ], axis=2)
                k_np = np.concatenate([
                    k_np[:, :, :npt, :],
                    _wave51_ref_interleaved_rope_np(k_np[:, :, npt:, :], cos_np, sin_np),
                ], axis=2)
            else:
                q_np = _wave51_ref_interleaved_rope_np(q_np, cos_np, sin_np)
                k_np = _wave51_ref_interleaved_rope_np(k_np, cos_np, sin_np)
            o_np = _wave51_ref_sdpa_np(q_np, k_np, v_np, is_causal=is_causal)
            return np.transpose(o_np, (0, 2, 1, 3)).reshape(b, seq, c)

        expected = ref_np(x)
        expected_alt = ref_np(x_alt)

        got_eager = step().float().cpu().numpy()
        np.testing.assert_allclose(got_eager, expected, atol=1.5e-2, rtol=1.5e-2)

        compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
        try:
            for _ in range(5):
                got = compiled().float().cpu().numpy()
                jt.sync_all(True)
                np.testing.assert_allclose(got, expected, atol=1.5e-2, rtol=1.5e-2)
            assert compiled.stats["graph"] >= 1

            x.copy_(x_alt)
            jt.sync_all(True)
            got_alt = compiled().float().cpu().numpy()
            jt.sync_all(True)
            np.testing.assert_allclose(got_alt, expected_alt, atol=1.5e-2, rtol=1.5e-2)
            assert float(np.abs(expected - got_alt).max()) > 1e-2
        finally:
            compiled.invalidate()


@pytest.mark.cuda
def test_lowbh_fp16_plain_attention_and_small_captured_linear():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5109)
    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0), forbid_backend_fallbacks():
        # Plain low-BH FP16 attention (no RoPE, non-multiple-of-64 sequence length)
        q = torch.tensor(rng.normal(scale=0.5, size=(1, 3, 130, 64)), dtype=torch.float16, device="cuda")
        k = torch.tensor(rng.normal(scale=0.5, size=(1, 3, 130, 64)), dtype=torch.float16, device="cuda")
        v = torch.tensor(rng.normal(scale=0.5, size=(1, 3, 130, 64)), dtype=torch.float16, device="cuda")
        jt.sync_all(True)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        ref = _wave51_ref_sdpa_np(q.float().cpu().numpy(), k.float().cpu().numpy(), v.float().cpu().numpy())
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, atol=1e-2, rtol=1e-2)

        # Captured small-M FP16 biased linear (rows=257, cin=192, cout=192 -> 9.47M >= 2^23)
        lin = nn.Linear(192, 192, bias=True).to(device="cuda", dtype=torch.float16)
        x = torch.tensor(rng.normal(scale=0.5, size=(1, 257, 192)), dtype=torch.float16, device="cuda")
        x_alt = torch.tensor(rng.normal(scale=0.5, size=(1, 257, 192)), dtype=torch.float16, device="cuda")
        jt.sync_all(True)
        ref1 = lin(x).float().cpu().numpy()
        ref2 = lin(x_alt).float().cpu().numpy()
        compiled = torch.compile(lambda: lin(x), mode="reduce-overhead", dynamic=False)
        try:
            for _ in range(5):
                got = compiled().float().cpu().numpy()
                jt.sync_all(True)
                np.testing.assert_allclose(got, ref1, atol=1e-2, rtol=1e-2)
            assert compiled.stats["graph"] >= 1
            x.copy_(x_alt)
            jt.sync_all(True)
            got2 = compiled().float().cpu().numpy()
            jt.sync_all(True)
            np.testing.assert_allclose(got2, ref2, atol=1e-2, rtol=1e-2)
        finally:
            compiled.invalidate()
