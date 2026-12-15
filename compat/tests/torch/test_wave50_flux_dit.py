"""Wave 50A Flux2/Flux/SD3.5 DiT regression tests:
- Non-affine nn.LayerNorm preserving _jt_plain_ln & AdaLN / gated-residual fusion
- Pending-view & PackedLinears-slice RMSNorm (single & fused dual Q/K, round_before_weight)
- Fused RMSNorm + Interleaved RoPE (including transpose(1, 2) unwrapping & mutation guards)
- BF16 TensorCore MMA FlashAttention-2 (head_dim=64, causal & non-causal, Split-KV,
  strided BSHD/BHSD & PackedLinears views, sequence-major output cancellation)
"""

import copy
import pickle

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

import jittor as jt
from jittor._runtime.dispatch import override_kernel, select_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks


def _ref_layer_norm_np(x_np, eps=1e-6):
    x32 = x_np.astype(np.float32)
    mean = x32.mean(axis=-1, keepdims=True)
    var = ((x32 - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x32 - mean) / np.sqrt(var + eps)


def _ref_rms_norm_np(x_np, w_np, eps=1e-6, round_before_weight=False, dtype=torch.bfloat16):
    x32 = x_np.astype(np.float32)
    inv = 1.0 / np.sqrt((x32 * x32).mean(axis=-1, keepdims=True) + eps)
    normed = x32 * inv
    if round_before_weight:
        normed = torch.tensor(normed, dtype=dtype).float().numpy()
    return torch.tensor(normed * w_np.astype(np.float32), dtype=dtype).float().numpy()


def _ref_interleaved_rope_np(x_np, cos_np, sin_np, dtype=torch.bfloat16):
    x32 = x_np.astype(np.float32)
    real = x32[..., 0::2]
    imag = x32[..., 1::2]
    rot = np.stack((-imag, real), axis=-1).reshape(x32.shape)
    out = x32 * cos_np.astype(np.float32) + rot * sin_np.astype(np.float32)
    return torch.tensor(out, dtype=dtype).float().numpy()


def _ref_sdpa_np(q_np, k_np, v_np, scale=None, is_causal=False):
    q32 = q_np.astype(np.float32)
    k32 = k_np.astype(np.float32)
    v32 = v_np.astype(np.float32)
    d = q32.shape[-1]
    sc = (1.0 / np.sqrt(d)) if scale is None else float(scale)
    scores = np.matmul(q32, np.swapaxes(k32, -1, -2)) * sc
    if is_causal:
        lq, lk = scores.shape[-2], scores.shape[-1]
        mask = np.triu(np.ones((lq, lk), dtype=bool), k=1)
        scores = np.where(mask, -np.inf, scores)
    m = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - m)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.matmul(probs, v32)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_non_affine_nn_layernorm_fuses_adaln_and_gated_residual(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5001)
    width = 512
    seq = 64
    with torch.no_grad(), forbid_backend_fallbacks():
        ln_mod = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6).to("cuda")
        # Pickle and deepcopy must stay healthy for non-affine LayerNorm modules.
        assert isinstance(copy.deepcopy(ln_mod), nn.LayerNorm)
        assert isinstance(pickle.loads(pickle.dumps(ln_mod)), nn.LayerNorm)

        x = torch.tensor(rng.normal(size=(1, seq, width)), dtype=dtype, device="cuda")
        delta = torch.tensor(rng.normal(size=(1, seq, width)), dtype=dtype, device="cuda")
        gate = torch.tensor(rng.normal(size=(1, 1, width)), dtype=dtype, device="cuda")
        scale = torch.tensor(rng.normal(size=(1, 1, width)), dtype=dtype, device="cuda")
        shift = torch.tensor(rng.normal(size=(1, 1, width)), dtype=dtype, device="cuda")
        jt.sync_all(True)

        # Direct call attaches _jt_plain_ln even through nn.LayerNorm.__call__.
        plain = ln_mod(x)
        assert getattr(plain, "_jt_plain_ln", None) is not None

        def step():
            h = x + gate * delta
            return ln_mod(h) * (1 + scale) + shift, h

        y, h = step()
        jt.sync([y, h])

        if dtype in (torch.bfloat16, torch.float16):
            with jt.profile(device=True, memory=False) as prof:
                y, h = step()
                jt.sync([y, h])
            kernels = [k["name"] for k in prof.result.kernel_records]
            assert any("mln_" in name for name in kernels), kernels

        x_np = x.float().cpu().numpy()
        d_np = delta.float().cpu().numpy()
        g_np = gate.float().cpu().numpy()
        s_np = scale.float().cpu().numpy()
        b_np = shift.float().cpu().numpy()
        h_ref = torch.tensor(x_np + g_np * d_np, dtype=dtype).float().numpy()
        ln_ref = torch.tensor(_ref_layer_norm_np(h_ref, 1e-6), dtype=dtype).float().numpy()
        scale_plus_1 = torch.tensor(1.0 + s_np, dtype=dtype).float().numpy()
        y_ref = torch.tensor(
            torch.tensor(ln_ref * scale_plus_1, dtype=dtype).float().numpy() + b_np,
            dtype=dtype,
        ).float().numpy()
        tol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
        np.testing.assert_allclose(h.float().cpu().numpy(), h_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(y.float().cpu().numpy(), y_ref, atol=tol, rtol=tol)


@pytest.mark.cuda
def test_affine_nn_layernorm_unaffected():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(5002)
    with torch.no_grad(), forbid_backend_fallbacks():
        ln_aff = nn.LayerNorm(256, elementwise_affine=True, eps=1e-5).to("cuda", dtype=torch.bfloat16)
        x = torch.tensor(rng.normal(size=(2, 16, 256)), dtype=torch.bfloat16, device="cuda")
        y = ln_aff(x)
        assert getattr(y, "_jt_plain_ln", None) is None
        ref = _ref_layer_norm_np(x.float().cpu().numpy(), 1e-5)
        np.testing.assert_allclose(y.float().cpu().numpy(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("round_before_weight", [False, True])
def test_packed_dual_rms_norm_view_matches_reference(dtype, round_before_weight):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from jittor.nn.functional._parallel_linear import PackedLinears, parallel_linear_scope
    from jittor._runtime.dispatch import try_dispatch

    rng = np.random.default_rng(5003)
    B, S, H, D = 1, 128, 8, 64
    with torch.no_grad(), forbid_backend_fallbacks():
        packed = torch.tensor(rng.normal(size=(B, S, 3 * H * D)), dtype=dtype, device="cuda")
        w_q = torch.tensor(rng.normal(size=(D,)), dtype=dtype, device="cuda")
        w_k = torch.tensor(rng.normal(size=(D,)), dtype=dtype, device="cuda")
        jt.sync_all(True)

        cap = "nn.rms_norm.inference" if round_before_weight else "nn.rms_norm.single_round.inference"

        def run():
            planner = PackedLinears.__new__(PackedLinears)
            planner.slices = {}
            with parallel_linear_scope(planner):
                q_sl = packed[:, :, :H * D].contiguous()
                k_sl = packed[:, :, H * D:2 * H * D].contiguous()
                planner.slices[q_sl.id] = (packed, 0, H * D)
                planner.slices[k_sl.id] = (packed, H * D, 2 * H * D)
                q4 = q_sl.reshape(B, S, H, D).transpose(1, 2)
                k4 = k_sl.reshape(B, S, H, D).transpose(1, 2)
                qn = try_dispatch(cap, q4, w_q, 1e-6)
                kn = try_dispatch(cap, k4, w_k, 1e-6)
            return qn, kn

        qn, kn = run()
        jt.sync([qn, kn])
        with jt.profile(device=True, memory=False) as prof:
            qn, kn = run()
            jt.sync([qn, kn])
        kernels = [k["name"] for k in prof.result.kernel_records]
        assert any("rms_norm_dual_subwarp_2b" in name for name in kernels), kernels
        assert not any("contiguous" in name for name in kernels), kernels

        p_np = packed.float().cpu().numpy()
        q_np = p_np[:, :, :H * D].reshape(B, S, H, D).transpose(0, 2, 1, 3)
        k_np = p_np[:, :, H * D:2 * H * D].reshape(B, S, H, D).transpose(0, 2, 1, 3)
        q_ref = _ref_rms_norm_np(q_np, w_q.float().cpu().numpy(), 1e-6, round_before_weight, dtype)
        k_ref = _ref_rms_norm_np(k_np, w_k.float().cpu().numpy(), 1e-6, round_before_weight, dtype)
        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        np.testing.assert_allclose(qn.float().cpu().numpy(), q_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(kn.float().cpu().numpy(), k_ref, atol=tol, rtol=tol)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("transpose_before_rope", [False, True])
def test_fused_rms_norm_interleaved_rope_matches_unfused(dtype, transpose_before_rope):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from jittor._runtime.dispatch import try_dispatch

    rng = np.random.default_rng(5004)
    B, S, H, D = 1, 133, 8, 64
    with torch.no_grad(), forbid_backend_fallbacks():
        src = torch.tensor(rng.normal(size=(B, S, 3 * H * D)), dtype=dtype, device="cuda")
        w = torch.tensor(rng.normal(size=(D,)), dtype=dtype, device="cuda")
        theta = rng.uniform(-np.pi, np.pi, size=(S, D // 2)).astype(np.float32)
        cos_2d = np.repeat(np.cos(theta), 2, axis=-1)
        sin_2d = np.repeat(np.sin(theta), 2, axis=-1)
        if transpose_before_rope:
            cos = torch.tensor(cos_2d[None, None, :, :], dtype=torch.float32, device="cuda")
            sin = torch.tensor(sin_2d[None, None, :, :], dtype=torch.float32, device="cuda")
        else:
            cos = torch.tensor(cos_2d[None, :, None, :], dtype=torch.float32, device="cuda")
            sin = torch.tensor(sin_2d[None, :, None, :], dtype=torch.float32, device="cuda")
        jt.sync_all(True)

        def apply_interleaved_rope(x, c, s):
            x_real, x_imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
            x_rotated = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
            return (x.float() * c + x_rotated.float() * s).to(x.dtype)

        def run():
            q_view = src[:, :, :H * D].unflatten(-1, (H, D))
            qn = try_dispatch("nn.rms_norm.view.inference", q_view, w, 1e-6)
            if transpose_before_rope:
                qn = qn.transpose(1, 2)
            return apply_interleaved_rope(qn, cos, sin)

        out = run()
        out.sync()
        with jt.profile(device=True, memory=False) as prof:
            out = run()
            out.sync()
        kernels = [k["name"] for k in prof.result.kernel_records]
        assert any("rms_norm_interleaved_rope_subwarp_2b" in name for name in kernels), kernels
        assert not any("interleaved_rope_vec" in name for name in kernels), kernels

        q_np = src.float().cpu().numpy()[:, :, :H * D].reshape(B, S, H, D)
        qn_ref = _ref_rms_norm_np(q_np, w.float().cpu().numpy(), 1e-6, False, dtype)
        if transpose_before_rope:
            qn_ref = qn_ref.transpose(0, 2, 1, 3)
            c_np, s_np = cos_2d[None, None, :, :], sin_2d[None, None, :, :]
        else:
            c_np, s_np = cos_2d[None, :, None, :], sin_2d[None, :, None, :]
        ref = _ref_interleaved_rope_np(qn_ref, c_np, s_np, dtype)
        tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, atol=tol, rtol=tol)


@pytest.mark.cuda
def test_fused_rms_norm_interleaved_rope_respects_mutation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    from jittor._runtime.dispatch import try_dispatch

    rng = np.random.default_rng(5005)
    B, S, H, D = 1, 32, 4, 64
    with torch.no_grad(), forbid_backend_fallbacks():
        src = torch.tensor(rng.normal(size=(B, S, H, D)), dtype=torch.bfloat16, device="cuda")
        w = torch.tensor(rng.normal(size=(D,)), dtype=torch.bfloat16, device="cuda")
        cos = torch.ones((1, S, 1, D), dtype=torch.float32, device="cuda")
        sin = torch.zeros((1, S, 1, D), dtype=torch.float32, device="cuda")
        qn = try_dispatch("nn.rms_norm.single_round.inference", src, w, 1e-6)
        qn.sync()
        # Mutate w after qn was materialized; RoPE must NOT re-read mutated w.
        qn_before = qn.float().cpu().numpy().copy()
        w.fill_(10.0)
        x_real, x_imag = qn.reshape(*qn.shape[:-1], -1, 2).unbind(-1)
        x_rot = torch.stack([-x_imag, x_real], dim=-1).flatten(3)
        out = (qn.float() * cos + x_rot.float() * sin).to(qn.dtype)
        np.testing.assert_allclose(out.float().cpu().numpy(), qn_before, atol=1e-3, rtol=1e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("shape_cfg", [
    (1, 8, 1101, 1101, False, "bshd"),   # Flux / Flux2 Split-KV SK=3
    (1, 24, 1101, 1101, False, "bhsd"),  # SD3.5 joint Split-KV SK=2
    (1, 24, 1024, 1024, False, "bshd"),  # SD3.5 dual SK=1
    (1, 4, 129, 197, False, "bshd"),     # Non-multiple-of-64 rectangular
    (1, 6, 257, 257, True, "bhsd"),      # Causal non-multiple-of-64
])
def test_bf16_mma_fa2_d64_accuracy_and_dispatch(shape_cfg):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    archs = tuple(int(a) for a in getattr(jt.flags, "cuda_archs", ()) or ())
    if not archs or min(archs) < 80:
        pytest.skip("SM80+ required for BF16 MMA FlashAttention-2")

    B, H, Lq, Lk, is_causal, layout = shape_cfg
    D = 64
    rng = np.random.default_rng(5010 + Lq + Lk + H + int(is_causal))
    with torch.no_grad(), forbid_backend_fallbacks():
        if layout == "bshd":
            q_raw = torch.tensor(rng.normal(scale=0.5, size=(B, Lq, H, D)), dtype=torch.bfloat16, device="cuda")
            k_raw = torch.tensor(rng.normal(scale=0.5, size=(B, Lk, H, D)), dtype=torch.bfloat16, device="cuda")
            v_raw = torch.tensor(rng.normal(scale=0.5, size=(B, Lk, H, D)), dtype=torch.bfloat16, device="cuda")
            q, k, v = q_raw.transpose(1, 2), k_raw.transpose(1, 2), v_raw.transpose(1, 2)
        else:
            q = torch.tensor(rng.normal(scale=0.5, size=(B, H, Lq, D)), dtype=torch.bfloat16, device="cuda")
            k = torch.tensor(rng.normal(scale=0.5, size=(B, H, Lk, D)), dtype=torch.bfloat16, device="cuda")
            v = torch.tensor(rng.normal(scale=0.5, size=(B, H, Lk, D)), dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        chosen = select_kernel("nn.fused_attention", q, k, v, is_causal=is_causal)
        from jittor.backends.cuda.kernels.nn import flash_attention_cuda as fa2
        assert fa2._bf16_mma_fa2_d64_cuda is fa2._bf16_mma_fa2_cuda
        assert chosen is fa2._bf16_mma_fa2_cuda

        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        # Downstream transpose(1, 2).reshape(B, Lq, H * D) must be zero-copy!
        flat = out.transpose(1, 2).reshape(B, Lq, H * D)
        flat.sync()

        with jt.profile(device=True, memory=False) as prof:
            out2 = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
            flat2 = out2.transpose(1, 2).reshape(B, Lq, H * D)
            flat2.sync()
        kernels = [rec["name"] for rec in prof.result.kernel_records]
        assert any("jt_bf16_mma_fa2_d64" in name for name in kernels), kernels
        assert not any("contiguous" in name for name in kernels), kernels

        # Compare against exact FP32 reference on the first 2 heads (fast & tight)
        q_np = q[:, :2].float().cpu().numpy()
        k_np = k[:, :2].float().cpu().numpy()
        v_np = v[:, :2].float().cpu().numpy()
        ref = _ref_sdpa_np(q_np, k_np, v_np, is_causal=is_causal)
        got = out[:, :2].float().cpu().numpy()
        np.testing.assert_allclose(got, ref, atol=2e-2, rtol=2e-2)
        np.testing.assert_allclose(
            flat.reshape(B, Lq, H, D).transpose(1, 2)[:, :2].float().cpu().numpy(),
            got, atol=0.0, rtol=0.0,
        )


@pytest.mark.cuda
def test_bf16_mma_fa2_d64_peels_packed_qkv_and_replays_step_capture():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    archs = tuple(int(a) for a in getattr(jt.flags, "cuda_archs", ()) or ())
    if not archs or min(archs) < 80:
        pytest.skip("SM80+ required for BF16 MMA FlashAttention-2")

    rng = np.random.default_rng(5020)
    B, S, H, D = 1, 256, 8, 64
    dim = H * D
    with torch.no_grad(), forbid_backend_fallbacks():
        to_q = nn.Linear(dim, dim, bias=False).to("cuda", dtype=torch.bfloat16)
        to_k = nn.Linear(dim, dim, bias=False).to("cuda", dtype=torch.bfloat16)
        to_v = nn.Linear(dim, dim, bias=False).to("cuda", dtype=torch.bfloat16)
        x = torch.tensor(rng.normal(scale=0.5, size=(B, S, dim)), dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        def forward(inp):
            q = to_q(inp).reshape(B, S, H, D).transpose(1, 2)
            k = to_k(inp).reshape(B, S, H, D).transpose(1, 2)
            v = to_v(inp).reshape(B, S, H, D).transpose(1, 2)
            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, S, dim)

        compiled = torch.compile(forward, mode="reduce-overhead", dynamic=False)
        ref_out = forward(x).float().cpu().numpy()
        for _ in range(6):
            got = compiled(x)
            got.sync()
        np.testing.assert_allclose(got.float().cpu().numpy(), ref_out, atol=2e-2, rtol=2e-2)
        assert compiled.stats.get("replayed", 0) >= 1 or compiled.stats.get("graph", 0) >= 1


@pytest.mark.parametrize(
    "b,h,l0,l1,is_causal",
    [
        (1, 24, 1024, 77, False),   # SD3.5 joint attention (SK=2, tile-aligned L0)
        (1, 8, 96, 80, False),      # L0 not multiple of 64 (straddling tile)
        (2, 4, 128, 64, True),      # Causal two-stream concat
    ],
)
def test_bf16_mma_fa2_d64_two_stream_concat_fusion(b, h, l0, l1, is_causal):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    archs = tuple(int(a) for a in getattr(jt.flags, "cuda_archs", ()) or ())
    if not archs or min(archs) < 80:
        pytest.skip("SM80+ required for BF16 MMA FlashAttention-2")

    rng = np.random.default_rng(5030 + l0 + l1 + int(is_causal))
    d = 64
    q0_np = rng.normal(scale=0.5, size=(b, h, l0, d)).astype(np.float32)
    q1_np = rng.normal(scale=0.5, size=(b, h, l1, d)).astype(np.float32)
    k0_np = rng.normal(scale=0.5, size=(b, h, l0, d)).astype(np.float32)
    k1_np = rng.normal(scale=0.5, size=(b, h, l1, d)).astype(np.float32)
    v0_np = rng.normal(scale=0.5, size=(b, h, l0, d)).astype(np.float32)
    v1_np = rng.normal(scale=0.5, size=(b, h, l1, d)).astype(np.float32)

    with torch.no_grad(), forbid_backend_fallbacks():
        q0 = torch.tensor(q0_np, dtype=torch.bfloat16, device="cuda")
        q1 = torch.tensor(q1_np, dtype=torch.bfloat16, device="cuda")
        k0 = torch.tensor(k0_np, dtype=torch.bfloat16, device="cuda")
        k1 = torch.tensor(k1_np, dtype=torch.bfloat16, device="cuda")
        v0 = torch.tensor(v0_np, dtype=torch.bfloat16, device="cuda")
        v1 = torch.tensor(v1_np, dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        with jt.flag_scope(keep_graph=2):
            q = torch.cat([q0, q1], dim=2)
            k = torch.cat([k0, k1], dim=2)
            v = torch.cat([v0, v1], dim=2)
            assert not q.is_finished and not k.is_finished and not v.is_finished
            out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
            got = out[:, :2].float().cpu().numpy()

        q_ref = np.concatenate([q0[:, :2].float().cpu().numpy(), q1[:, :2].float().cpu().numpy()], axis=2)
        k_ref = np.concatenate([k0[:, :2].float().cpu().numpy(), k1[:, :2].float().cpu().numpy()], axis=2)
        v_ref = np.concatenate([v0[:, :2].float().cpu().numpy(), v1[:, :2].float().cpu().numpy()], axis=2)
        ref = _ref_sdpa_np(q_ref, k_ref, v_ref, is_causal=is_causal)

    np.testing.assert_allclose(got, ref, atol=2.5e-2, rtol=2.5e-2)


def test_bf16_mma_fa2_d64_two_stream_packed_v_step_capture():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    archs = tuple(int(a) for a in getattr(jt.flags, "cuda_archs", ()) or ())
    if not archs or min(archs) < 80:
        pytest.skip("SM80+ required for BF16 MMA FlashAttention-2")

    rng = np.random.default_rng(5040)
    B, L0, L1, H, D = 1, 256, 77, 8, 64
    dim = H * D
    with torch.no_grad(), forbid_backend_fallbacks():
        to_q = nn.Linear(dim, dim, bias=True).to("cuda", dtype=torch.bfloat16)
        to_k = nn.Linear(dim, dim, bias=True).to("cuda", dtype=torch.bfloat16)
        to_v = nn.Linear(dim, dim, bias=True).to("cuda", dtype=torch.bfloat16)
        add_q = nn.Linear(dim, dim, bias=True).to("cuda", dtype=torch.bfloat16)
        add_k = nn.Linear(dim, dim, bias=True).to("cuda", dtype=torch.bfloat16)
        add_v = nn.Linear(dim, dim, bias=True).to("cuda", dtype=torch.bfloat16)
        x0 = torch.tensor(rng.normal(scale=0.5, size=(B, L0, dim)), dtype=torch.bfloat16, device="cuda")
        x1 = torch.tensor(rng.normal(scale=0.5, size=(B, L1, dim)), dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        def forward(a, b_):
            q0 = to_q(a).reshape(B, L0, H, D).transpose(1, 2)
            k0 = to_k(a).reshape(B, L0, H, D).transpose(1, 2)
            v0 = to_v(a).reshape(B, L0, H, D).transpose(1, 2)
            q1 = add_q(b_).reshape(B, L1, H, D).transpose(1, 2)
            k1 = add_k(b_).reshape(B, L1, H, D).transpose(1, 2)
            v1 = add_v(b_).reshape(B, L1, H, D).transpose(1, 2)
            q = torch.cat([q0, q1], dim=2)
            k = torch.cat([k0, k1], dim=2)
            v = torch.cat([v0, v1], dim=2)
            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L0 + L1, dim)

        compiled = torch.compile(forward, mode="reduce-overhead", dynamic=False)
        ref_out = forward(x0, x1).float().cpu().numpy()
        for _ in range(6):
            got = compiled(x0, x1)
            got.sync()
        np.testing.assert_allclose(got.float().cpu().numpy(), ref_out, atol=2.5e-2, rtol=2.5e-2)
        assert compiled.stats.get("replayed", 0) >= 1 or compiled.stats.get("graph", 0) >= 1
