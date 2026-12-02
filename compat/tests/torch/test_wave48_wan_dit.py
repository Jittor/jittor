"""Wave 48 Wan Video DiT regression tests: layout propagation, fused norms, RoPE, and SDPA."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

import jittor as jt
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_rank3_patch_embedding_transpose_does_not_poison_residual_stream(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4801)
    with torch.no_grad(), forbid_backend_fallbacks():
        # Simulate Wan patch_embedding(x).flatten(2).transpose(1, 2) -> [1, S, C]
        patch = torch.tensor(rng.normal(size=(1, 64, 4, 8)), dtype=torch.bfloat16, device=device)
        h = patch.flatten(2).transpose(1, 2)
        assert not h._storage_is_contiguous()
        assert tuple(h._storage_strides()) == (64 * 32, 1, 32)

        hf = h.float()
        assert hf._storage_is_contiguous()
        assert hf._producer_unary() == "float32"

        attn_out = torch.tensor(rng.normal(size=(1, 32, 64)), dtype=torch.bfloat16, device=device)
        gate = torch.tensor(rng.normal(size=(1, 1, 64)), dtype=torch.float32, device=device)
        h1 = (h.float() + attn_out.float() * gate).type_as(h)
        assert h1._storage_is_contiguous()
        assert tuple(h1._storage_strides()) == (32 * 64, 64, 1)

        ff_out = torch.tensor(rng.normal(size=(1, 32, 64)), dtype=torch.bfloat16, device=device)
        h2 = (h1.float() + ff_out.float() * gate).type_as(h1)
        assert h2._storage_is_contiguous()

        h_np = h.float().cpu().numpy()
        a_np = attn_out.float().cpu().numpy()
        f_np = ff_out.float().cpu().numpy()
        g_np = gate.float().cpu().numpy()
        ref1 = torch.tensor(h_np + a_np * g_np, dtype=torch.bfloat16).float().numpy()
        ref2 = torch.tensor(ref1 + f_np * g_np, dtype=torch.bfloat16).float().numpy()
        np.testing.assert_allclose(h2.float().cpu().numpy(), ref2, atol=1e-3, rtol=1e-3)

        # 4D NHWC channels-last pending dense residual must still preserve permuted layout.
        root4 = jt.array(rng.normal(size=(1, 4, 5, 3)).astype(np.float32)).stop_grad()
        view4 = root4._storage_permute((0, 3, 1, 2))
        pending4 = (jt.ones((1, 3, 4, 5)) + jt.ones((1, 3, 4, 5))).stop_grad()
        res4 = view4 + pending4
        assert not res4._storage_is_contiguous()
        assert tuple(res4._storage_strides()) == (60, 1, 15, 3)


@pytest.mark.cuda
def test_non_affine_layer_norm_preserves_plain_ln_tag_and_fuses_modulation():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4802)
    width = 256
    with torch.no_grad(), forbid_backend_fallbacks():
        x = torch.tensor(rng.normal(size=(1, 32, width)), dtype=torch.bfloat16, device="cuda")
        scale = torch.tensor(rng.normal(size=(1, 32, width)), dtype=torch.float32, device="cuda")
        shift = torch.tensor(rng.normal(size=(1, 32, width)), dtype=torch.float32, device="cuda")
        jt.sync_all(True)

        ln = F.layer_norm(x.float(), (width,), eps=1e-6)
        assert getattr(ln, "_jt_plain_ln", None) is not None

        def run_mod():
            return (F.layer_norm(x.float(), (width,), eps=1e-6) * (1 + scale) + shift).type_as(x)

        out = run_mod()
        out.sync()
        with jt.profile(device=True, memory=False) as prof:
            out = run_mod()
            out.sync()
        kernels = [k["name"] for k in prof.result.kernel_records]
        assert sum("mln_" in name for name in kernels) == 1
        assert all("k_layer_norm_block" not in name for name in kernels)
        assert all("jittor_nvrtc_kernel" not in name for name in kernels)

        with override_kernel("nn.layer_norm.modulated.mixed", "cuda", None):
            ref = run_mod()
            ref.sync()
        np.testing.assert_allclose(out.float().cpu().numpy(), ref.float().cpu().numpy(), atol=1e-3, rtol=1e-3)


@pytest.mark.cuda
@pytest.mark.parametrize("param_dtype", [torch.bfloat16, torch.float32])
def test_wan_block_fused_norm_and_gated_residuals(param_dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4803)
    seq, dim = 64, 256
    with torch.no_grad(), forbid_backend_fallbacks():
        h0 = torch.tensor(rng.normal(size=(1, seq, dim)), dtype=torch.bfloat16, device="cuda")
        attn1_out = torch.tensor(rng.normal(size=(1, seq, dim)), dtype=torch.bfloat16, device="cuda")
        attn2_out = torch.tensor(rng.normal(size=(1, seq, dim)), dtype=torch.bfloat16, device="cuda")
        ff_out = torch.tensor(rng.normal(size=(1, seq, dim)), dtype=torch.bfloat16, device="cuda")
        table = torch.tensor(rng.normal(size=(1, 6, dim)), dtype=torch.float32, device="cuda")
        temb = torch.tensor(rng.normal(size=(1, seq, 6, dim)), dtype=torch.bfloat16, device="cuda")
        w2 = torch.tensor(rng.normal(size=(dim,)), dtype=param_dtype, device="cuda")
        b2 = torch.tensor(rng.normal(size=(dim,)), dtype=param_dtype, device="cuda")
        jt.sync_all(True)

        def wan_norm_chain(materialize_terms=False):
            terms = table.unsqueeze(1) + temb.float()
            if materialize_terms:
                terms.sync()
            s_msa, sc_msa, g_msa, c_s_msa, c_sc_msa, c_g_msa = [
                t.squeeze(2) for t in terms.chunk(6, dim=2)
            ]
            n1 = (F.layer_norm(h0.float(), (dim,), eps=1e-6) * (1 + sc_msa) + s_msa).type_as(h0)
            h1 = (h0.float() + attn1_out * g_msa).type_as(h0)
            n2 = F.layer_norm(h1.float(), (dim,), w2.float(), b2.float(), eps=1e-6).type_as(h1)
            h2 = h1 + attn2_out
            n3 = (F.layer_norm(h2.float(), (dim,), eps=1e-6) * (1 + c_sc_msa) + c_s_msa).type_as(h2)
            h3 = (h2.float() + ff_out * c_g_msa).type_as(h2)
            n1_next = (F.layer_norm(h3.float(), (dim,), eps=1e-6) * (1 + sc_msa) + s_msa).type_as(h3)
            return n1, n2, n3, n1_next, h3

        with override_kernel("nn.layer_norm.modulated.mixed", "cuda", None):
            refs = wan_norm_chain(materialize_terms=True)
            jt.sync_all(True)

        # Disable auto_flush_ops in this synthetic multi-norm chain so the
        # executor does not split n1_next mid-expression before .type_as(h3).
        with jt.flag_scope(auto_flush_ops=0):
            # Warmup JIT once
            outs = wan_norm_chain(materialize_terms=False)
            jt.sync_all(True)

            with jt.profile(device=True, memory=False) as prof:
                outs = wan_norm_chain(materialize_terms=False)
                jt.sync_all(True)

        kernels = [k["name"] for k in prof.result.kernel_records]
        # 4 norms (n1, n2+h1, n3+h2, n1_next+h3) should all hit mln_vec2b!
        assert sum("mln_vec2b" in name for name in kernels) == 4, f"Expected 4 mln_vec2b kernels, got: {kernels}"
        assert all("k_layer_norm" not in name for name in kernels), f"Unexpected unfused LN: {kernels}"
        assert all("jittor_nvrtc_kernel" not in name for name in kernels), f"Unexpected NVRTC fallback: {kernels}"

        for idx, (actual, expected) in enumerate(zip(outs, refs)):
            assert actual.dtype == torch.bfloat16
            np.testing.assert_allclose(
                actual.float().cpu().numpy(),
                expected.float().cpu().numpy(),
                atol=2e-2,
                rtol=2e-2,
                err_msg=f"Mismatch on output {idx}",
            )


@pytest.mark.cuda
def test_modulated_layer_norm_recovers_narrow_after_flush():
    """Even after x = h.float() is flushed, modulation recovers BF16 mln_vec2b + additive terms."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4806)
    seq, dim = 64, 256
    with torch.no_grad(), forbid_backend_fallbacks():
        h = torch.tensor(rng.normal(size=(1, seq, dim)), dtype=torch.bfloat16, device="cuda")
        table = torch.tensor(rng.normal(size=(1, 6, dim)), dtype=torch.float32, device="cuda")
        temb = torch.tensor(rng.normal(size=(1, seq, 6, dim)), dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        def run(materialize_terms=False):
            hf = h.float()
            # Simulate an auto-flush materializing hf while modulation views stay pending
            hf.sync()
            terms = table.unsqueeze(1) + temb.float()
            if materialize_terms:
                terms.sync()
            s_msa, sc_msa = [t.squeeze(2) for t in terms.chunk(6, dim=2)[:2]]
            ln = F.layer_norm(hf, (dim,), eps=1e-6)
            return (ln * (1 + sc_msa) + s_msa).type_as(h)

        with override_kernel("nn.layer_norm.modulated.mixed", "cuda", None):
            ref = run(materialize_terms=True)
            ref.sync()

        out = run(materialize_terms=False)
        out.sync()
        with jt.profile(device=True, memory=False) as prof:
            out = run(materialize_terms=False)
            out.sync()
        kernels = [k["name"] for k in prof.result.kernel_records]
        assert sum("mln_vec2b" in name for name in kernels) == 1, f"Expected 1 mln_vec2b, got: {kernels}"
        assert all("mln_vec4b" not in name for name in kernels), f"Unexpected FP32 mln_vec4b: {kernels}"
        # Verify the 6-way table+temb.float() never materialized
        assert all(op["out_bytes"] < 6 * seq * dim * 4 for op in prof.result.op_records)
        np.testing.assert_allclose(out.float().cpu().numpy(), ref.float().cpu().numpy(), atol=2e-2, rtol=2e-2)


@pytest.mark.cuda
def test_module_boundary_flush_does_not_materialize_plain_ln_before_modulation():
    """Returning FP32LayerNorm from nn.Module must not auto-flush before modulation fuses."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4807)
    seq, dim = 64, 256

    class PlainFP32LN(torch.nn.Module):
        def forward(self, x):
            return F.layer_norm(x.float(), (dim,), eps=1e-6).type_as(x)

    with torch.no_grad(), forbid_backend_fallbacks():
        norm = PlainFP32LN()
        h0 = torch.tensor(rng.normal(size=(1, seq, dim)), dtype=torch.bfloat16, device="cuda")
        res = torch.tensor(rng.normal(size=(1, seq, dim)), dtype=torch.bfloat16, device="cuda")
        table = torch.tensor(rng.normal(size=(1, 6, dim)), dtype=torch.float32, device="cuda")
        temb = torch.tensor(rng.normal(size=(1, seq, 6, dim)), dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        def run(check_lazy=False):
            terms = table.unsqueeze(1) + temb.float()
            s_msa, sc_msa = [t.squeeze(2) for t in terms.chunk(6, dim=2)[:2]]
            h = h0 + res
            hf = h.float()
            ln = norm(hf)
            if check_lazy:
                assert not ln.is_finished, "Module boundary flush materialized FP32LayerNorm"
                assert not hf.is_finished, "Module boundary flush materialized FP32 cast"
                assert not h.is_finished, "Module boundary flush materialized upstream residual"
                assert getattr(ln, "_jt_plain_ln", None) is not None
            out = ln * (1 + sc_msa) + s_msa
            del hf, ln
            out = out.type_as(h)
            if check_lazy:
                assert out._producer_op() == "code"
            return out, h

        with jt.flag_scope(async_flush_ops=1, auto_flush_ops=128, auto_graph_replay=0):
            # Outside jt.profile so deferrable_flush() is active and exercises
            # Executor::flush_at_module_boundary() on both first and warm calls.
            out, h_out = run(check_lazy=True)
            jt.sync_all(True)
            out, h_out = run(check_lazy=True)
            jt.sync_all(True)
            with jt.profile(device=True, memory=False) as prof:
                out, h_out = run(check_lazy=True)
                jt.sync_all(True)
        kernels = [k["name"] for k in prof.result.kernel_records]
        assert sum("mln_vec2b" in name for name in kernels) == 1, f"Expected 1 mln_vec2b, got: {kernels}"
        assert all("k_layer_norm" not in name for name in kernels), f"Dead LN flushed: {kernels}"
        assert all("jittor_nvrtc_kernel" not in name for name in kernels), f"Dead residual flushed: {kernels}"


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("head_dim", [128, 24])
def test_interleaved_rope_vec8_matches_reference(dtype, head_dim):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4804)

    def _rotate(x):
        real, imag = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
        return torch.stack((-imag, real), dim=-1)

    def apply(x, cos, sin):
        rotated = _rotate(x).flatten(-2)
        return (x.float() * cos + rotated.float() * sin).to(x.dtype)

    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(cuda_kernel_math="strict"):
        x = torch.tensor(rng.normal(size=(1, 32, 8, head_dim)), dtype=dtype, device="cuda")
        cos = torch.tensor(rng.normal(size=(1, 32, 1, head_dim)), dtype=torch.float32, device="cuda")
        sin = torch.tensor(rng.normal(size=(1, 32, 1, head_dim)), dtype=torch.float32, device="cuda")
        jt.sync_all(True)

        with override_kernel("nn.interleaved_rope.inference", "cuda", None):
            expected = apply(x, cos, sin)
            expected.sync()

        actual = apply(x, cos, sin)
        actual.sync()
        with jt.profile(device=True, memory=False) as prof:
            actual = apply(x, cos, sin)
            actual.sync()
        kernels = [k["name"] for k in prof.result.kernel_records]
        if head_dim % 8 == 0:
            assert any("interleaved_rope_vec8" in name for name in kernels), f"Got kernels: {kernels}"
        np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())


@pytest.mark.cuda
@pytest.mark.parametrize("skv", [64, 32])
def test_cudnn_attention_seq_major_transpose_view_parity(skv):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4805 + skv)
    b, h, sq, d = 1, 8, 64, 128
    with torch.no_grad(), forbid_backend_fallbacks():
        q = torch.tensor(rng.normal(size=(b, sq, h, d)) * 0.2, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        k = torch.tensor(rng.normal(size=(b, skv, h, d)) * 0.2, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        v = torch.tensor(rng.normal(size=(b, skv, h, d)) * 0.2, dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        jt.sync_all(True)

        out = F.scaled_dot_product_attention(q, k, v)
        out.sync()

        qf, kf, vf = q.float().cpu().numpy(), k.float().cpu().numpy(), v.float().cpu().numpy()
        scores = np.matmul(qf, np.swapaxes(kf, -1, -2)) * (d ** -0.5)
        scores -= scores.max(axis=-1, keepdims=True)
        probs = np.exp(scores) / np.exp(scores).sum(axis=-1, keepdims=True)
        ref = np.matmul(probs, vf)
        np.testing.assert_allclose(out.float().cpu().numpy(), ref, atol=2e-2, rtol=2e-2)
