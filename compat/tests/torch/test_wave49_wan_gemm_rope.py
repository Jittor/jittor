"""Wave 49B regression tests: eager interleaved RoPE pair-assignment and cuBLASLt BF16 GEMM tuning."""

import re

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import jittor as jt
from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks


def _wan_rope(x, freqs_cos, freqs_sin, *, reverse_order=False):
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.empty_like(x)
    if reverse_order:
        out[..., 1::2] = x1 * sin + x2 * cos
        out[..., 0::2] = x1 * cos - x2 * sin
    else:
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
    return out.type_as(x)


def _assert_plan(source, *, max_splits, allow_3stage, allow_small_rank=False):
    calls = re.findall(r"\bjt_lt_check_algo_plans\s*\(([^()]*)\)\s*;", source)
    assert len(calls) == 1
    args = [arg.strip() for arg in calls[0].split(",")]
    assert args[:8] == ["lt", "op", "CUDA_R_16BF", "la", "lb", "lc", "candidates", "wsize"]
    # The optional trailing flag defaults to false in the shared header.
    if len(args) == 10:
        args.append("0")
    assert tuple(map(int, args[8:])) == (max_splits, int(allow_3stage), int(allow_small_rank))


def test_lt_linear_wave49_plan_search_contracts():
    from jittor.backends.cuda.kernels.cublas import lt_linear_cuda as lt

    # Header exposes wider tiles and gated 3-stage schedules.
    assert "CUBLASLT_MATMUL_TILE_256x64" in lt._HEADER
    assert "CUBLASLT_MATMUL_TILE_256x128" in lt._HEADER
    assert "CUBLASLT_MATMUL_STAGES_64x3" in lt._HEADER
    assert "CUBLASLT_MATMUL_STAGES_32x3" in lt._HEADER
    assert "bool allow_3stage" in lt._HEADER
    assert "bool allow_small_rank = false" in lt._HEADER

    # Large compute-bound BF16 biased linear gets 16B alignment hint, unsplit broadcast_op query, and allow_3stage=1.
    src_large = lt._source_cublaslt(2240, 5120, 13824, "bfloat16", capture=False, act="gelu_tanh")
    assert "CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES" in src_large
    assert "add_candidates(broadcast_op, la, bias_layout, wsize, true, false);" in src_large
    _assert_plan(src_large, max_splits=0, allow_3stage=True)

    # Medium-row LLM-like BF16 shape keeps COMPUTE_TYPE primary reduction and allow_3stage=0
    # so DRAM-cold multi-layer LLMs stay on >=4-stage schedules.
    src_llm = lt._source_cublaslt(512, 5120, 5120, "bfloat16", capture=False, act="")
    assert "CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;" in src_llm
    assert "CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES" not in src_llm
    _assert_plan(src_llm, max_splits=2, allow_3stage=False)

    # Bias-free _gemm_source keeps COMPUTE_TYPE primary reduction on small LLM shapes
    # while enabling 16B alignment + allow_3stage=1 + unsplit query on compute-bound shapes.
    src_gemm_small = lt._gemm_source("fwd", 512, 1536, 12288, "bfloat16",
                                     capture_tuning=True, bf16_inference=True, act="")
    assert "CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;" in src_gemm_small
    assert "CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES" not in src_gemm_small
    _assert_plan(src_gemm_small, max_splits=0, allow_3stage=False)

    src_gemm_large = lt._gemm_source("fwd", 2048, 2048, 2048, "bfloat16",
                                     capture_tuning=False, bf16_inference=True, act="")
    assert "CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES" in src_gemm_large
    assert "if (8)" in src_gemm_large
    _assert_plan(src_gemm_large, max_splits=2, allow_3stage=True)

    src_train = lt._gemm_source("dw", 512, 64, 1024, "bfloat16", capture_tuning=True)
    _assert_plan(src_train, max_splits=8, allow_3stage=False, allow_small_rank=True)
    src_infer = lt._gemm_source("fwd", 512, 64, 1024, "bfloat16", capture_tuning=True, bf16_inference=True)
    _assert_plan(src_infer, max_splits=0, allow_3stage=False)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("reverse_order", [False, True])
def test_eager_interleaved_rope_pair_assignment_dispatches_vec8_and_matches(dtype, reverse_order):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4901 + int(reverse_order))
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(cuda_kernel_math="strict"):
        x = torch.tensor(rng.normal(size=(1, 64, 8, 128)), dtype=dtype, device="cuda")
        fcos = torch.tensor(rng.normal(size=(1, 64, 1, 128)), dtype=dtype, device="cuda")
        fsin = torch.tensor(rng.normal(size=(1, 64, 1, 128)), dtype=dtype, device="cuda")
        jt.sync_all(True)

        with override_kernel("nn.interleaved_rope.inference", "cuda", None):
            expected = _wan_rope(x, fcos, fsin, reverse_order=reverse_order)
            expected.sync()

        # Warmup JIT outside profile
        actual = _wan_rope(x, fcos, fsin, reverse_order=reverse_order)
        actual.sync()

        with jt.profile(device=True, memory=False) as prof:
            actual = _wan_rope(x, fcos, fsin, reverse_order=reverse_order)
            jt.sync_all(True)

        kernels = [r["name"] for r in prof.result.kernel_records]
        assert any("interleaved_rope_vec8" in k for k in kernels), f"Expected vec8 RoPE, got: {kernels}"
        assert all("slice_func" not in k for k in kernels), f"Unexpected setitem slice_func: {kernels}"
        assert all("write_back" not in k for k in kernels), f"Unexpected write_back: {kernels}"
        assert all("jittor_nvrtc_kernel" not in k for k in kernels), f"Unexpected unfused NVRTC kernel: {kernels}"
        np.testing.assert_array_equal(actual.float().cpu().numpy(), expected.float().cpu().numpy())


@pytest.mark.cuda
def test_eager_interleaved_rope_preserves_views_aliases_mutations_and_autograd():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4902)
    with torch.no_grad(), jt.flag_scope(cuda_kernel_math="strict"):
        x = torch.tensor(rng.normal(size=(1, 16, 4, 32)), dtype=torch.bfloat16, device="cuda")
        fcos = torch.tensor(rng.normal(size=(1, 16, 1, 32)), dtype=torch.bfloat16, device="cuda")
        fsin = torch.tensor(rng.normal(size=(1, 16, 1, 32)), dtype=torch.bfloat16, device="cuda")
        jt.sync_all(True)

        with override_kernel("nn.interleaved_rope.inference", "cuda", None):
            ref = _wan_rope(x, fcos, fsin).float().cpu().numpy()

        x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = fcos[..., 0::2], fsin[..., 1::2]

        # 1. View created BEFORE first write must observe both writes.
        out_before = torch.empty_like(x)
        v_before = out_before.view(-1)
        out_before[..., 0::2] = x1 * cos - x2 * sin
        out_before[..., 1::2] = x1 * sin + x2 * cos
        jt.sync_all(True)
        np.testing.assert_array_equal(v_before.float().cpu().numpy(), ref.reshape(-1))

        # 2. View created BETWEEN first and second writes must observe both writes.
        out_mid = torch.empty_like(x)
        out_mid[..., 0::2] = x1 * cos - x2 * sin
        v_mid = out_mid.view(-1)
        out_mid[..., 1::2] = x1 * sin + x2 * cos
        jt.sync_all(True)
        np.testing.assert_array_equal(v_mid.float().cpu().numpy(), ref.reshape(-1))

        # 3. Direct mutation between writes must NOT be clobbered by fused replacement.
        out_mut = torch.empty_like(x)
        out_mut[..., 0::2] = x1 * cos - x2 * sin
        out_mut[0, 0, 0, 0] = 77.0
        out_mut[..., 1::2] = x1 * sin + x2 * cos
        jt.sync_all(True)
        assert float(out_mut[0, 0, 0, 0].float().item()) == 77.0

        # 4. Mutating an operand between writes must invalidate pair fusion and match unfused reference.
        def _run_operand_mutation():
            x_mut = x.clone()
            x_mut.sync()
            xm1, xm2 = x_mut.unflatten(-1, (-1, 2)).unbind(-1)
            out_opmut = torch.empty_like(x_mut)
            out_opmut[..., 0::2] = xm1 * cos - xm2 * sin
            x_mut.add_(1.0)
            xm1_b, xm2_b = x_mut.unflatten(-1, (-1, 2)).unbind(-1)
            out_opmut[..., 1::2] = xm1_b * sin + xm2_b * cos
            out_opmut.sync()
            return out_opmut

        with override_kernel("nn.interleaved_rope.inference", "cuda", None):
            ref_opmut = _run_operand_mutation().float().cpu().numpy()
        with jt.profile(device=True, memory=False) as prof_opmut:
            got_opmut = _run_operand_mutation().float().cpu().numpy()
        assert all("interleaved_rope" not in r["name"] for r in prof_opmut.result.kernel_records)
        np.testing.assert_array_equal(got_opmut, ref_opmut)

    # 5. Autograd outside no_grad must preserve exact gradients.
    xg = torch.tensor(rng.normal(size=(1, 8, 2, 16)), dtype=torch.float32, device="cuda", requires_grad=True)
    cg = torch.tensor(rng.normal(size=(1, 8, 1, 16)), dtype=torch.float32, device="cuda")
    sg = torch.tensor(rng.normal(size=(1, 8, 1, 16)), dtype=torch.float32, device="cuda")
    w = torch.tensor(rng.normal(size=(1, 8, 2, 16)), dtype=torch.float32, device="cuda")
    y = _wan_rope(xg, cg, sg)
    (y * w).sum().backward()
    jt.sync_all(True)

    # Analytical grad wrt x: dx_even = dy_even * cos + dy_odd * sin; dx_odd = -dy_even * sin + dy_odd * cos
    w_np = w.cpu().numpy()
    c_np = cg.cpu().numpy()[..., 0::2]
    s_np = sg.cpu().numpy()[..., 1::2]
    grad_ref = np.empty_like(w_np)
    grad_ref[..., 0::2] = w_np[..., 0::2] * c_np + w_np[..., 1::2] * s_np
    grad_ref[..., 1::2] = -w_np[..., 0::2] * s_np + w_np[..., 1::2] * c_np
    np.testing.assert_allclose(xg.grad.cpu().numpy(), grad_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.cuda
@pytest.mark.parametrize("act", ["none", "gelu_tanh"])
def test_large_compute_bound_bf16_linear_parity_and_capture(act):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4903 + (1 if act == "gelu_tanh" else 0))

    class LinearBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(1024, 1536, bias=True)

        def forward(self, x):
            y = self.fc(x)
            if act == "gelu_tanh":
                y = F.gelu(y, approximate="tanh")
            return y

    model = LinearBlock().to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.tensor(rng.normal(0.0, 0.2, size=(1, 1024, 1024)), dtype=torch.bfloat16, device="cuda")
    jt.sync_all(True)

    xf = x.float().cpu().numpy()
    wf = model.fc.weight.detach().float().cpu().numpy()
    bf = model.fc.bias.detach().float().cpu().numpy()
    ref = xf @ wf.T + bf
    if act == "gelu_tanh":
        ref = 0.5 * ref * (1.0 + np.tanh(0.7978845608028654 * (ref + 0.044715 * ref * ref * ref)))

    with torch.no_grad(), forbid_backend_fallbacks():
        eager_out = model(x).float().cpu().numpy()
        compiled = torch.compile(model, mode="reduce-overhead")
        for _ in range(4):
            comp_out = compiled(x)
        jt.sync_all(True)
        comp_np = comp_out.float().cpu().numpy()

    np.testing.assert_allclose(eager_out, ref, atol=5e-2, rtol=3e-2)
    np.testing.assert_allclose(comp_np, ref, atol=5e-2, rtol=3e-2)
    replay = compiled.__dict__.get("_replay")
    assert replay is not None and replay.stats.get("graph", 0) >= 1


@pytest.mark.cuda
def test_bf16_training_linear_with_none_or_compute_type_reduction_parity():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    rng = np.random.default_rng(4904)
    x_np = rng.normal(0.0, 0.15, size=(1024, 512)).astype(np.float32)
    w_np = rng.normal(0.0, 0.05, size=(1024, 512)).astype(np.float32)
    b_np = rng.normal(0.0, 0.05, size=(1024,)).astype(np.float32)
    g_np = rng.normal(0.0, 0.15, size=(1024, 1024)).astype(np.float32)

    x = torch.tensor(x_np, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = nn.Parameter(torch.tensor(w_np, device="cuda", dtype=torch.bfloat16))
    b = nn.Parameter(torch.tensor(b_np, device="cuda", dtype=torch.bfloat16))
    g = torch.tensor(g_np, device="cuda", dtype=torch.bfloat16)

    y = F.linear(x, w, b)
    (y * g).sum().backward()
    jt.sync_all(True)

    y_ref = x_np @ w_np.T + b_np
    dx_ref = g_np @ w_np
    dw_ref = g_np.T @ x_np
    db_ref = g_np.sum(axis=0)

    np.testing.assert_allclose(y.detach().float().cpu().numpy(), y_ref, atol=5e-2, rtol=3e-2)
    np.testing.assert_allclose(x.grad.float().cpu().numpy(), dx_ref, atol=5e-2, rtol=3e-2)
    np.testing.assert_allclose(w.grad.float().cpu().numpy(), dw_ref, atol=6e-2, rtol=4e-2)
    np.testing.assert_allclose(b.grad.float().cpu().numpy(), db_ref, atol=6e-2, rtol=4e-2)
