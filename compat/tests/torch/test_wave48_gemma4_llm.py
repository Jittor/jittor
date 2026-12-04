"""Wave 48E regression tests for general LLM inference optimizations."""

import math

import numpy as np
import pytest
import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F


def _require_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


class _SingleRoundRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, with_scale: bool = True):
        super().__init__()
        self.eps = eps
        self.with_scale = with_scale
        if self.with_scale:
            self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        mean_sq = x.pow(2).mean(-1, keepdim=True) + self.eps
        return x * torch.pow(mean_sq, -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self._norm(x.float())
        if self.with_scale:
            out = out * self.weight.float()
        return out.type_as(x)


class _VarianceEpsRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class _StandardGatedMLP(nn.Module):
    def __init__(self, hidden: int, inter: int, act_fn):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = act_fn

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class _CustomScaledMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return 0.5 * self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def test_gated_mlp_structural_classifier():
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import (
        is_standard_gated_mlp_class,
    )

    assert is_standard_gated_mlp_class(_StandardGatedMLP) is True
    assert is_standard_gated_mlp_class(_CustomScaledMLP) is False


def test_vmap_nested_mask_builder_cpu():
    from jittor.compat.torch.installers.numerical.batching import _compile_getitem_vmap_plan

    specs = (
        ((None, None, None, 0), 0),
        ((None, None, 0, None), 0),
        ((None, 0, None, None), 0),
        ((0, None, None, None), 0),
    )
    plan = _compile_getitem_vmap_plan(specs)
    assert plan is not None
    arity, level_count, mapped_axis = plan
    assert arity == 4
    assert level_count == 4
    assert mapped_axis == ((3, 0), (2, 1), (1, 2), (0, 3))

    def causal_fn(b, h, q, kv):
        return kv <= q

    fn = causal_fn
    for dims in ((None, None, None, 0), (None, None, 0, None),
                 (None, 0, None, None), (0, None, None, None)):
        fn = torch.vmap(fn, in_dims=dims, out_dims=0)

    b = torch.arange(1)
    h = torch.arange(1)
    q = torch.arange(8)
    kv = torch.arange(8)
    out = fn(b, h, q, kv)
    expected = torch.tril(torch.ones((1, 1, 8, 8), dtype=torch.bool))
    assert tuple(out.shape) == (1, 1, 8, 8)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("hidden", [256, 512, 1024, 1536, 2048])
@pytest.mark.parametrize("rows", [64, 512])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_rms_norm_warp_and_persist_parity(hidden, rows, dtype):
    _require_cuda()
    torch.manual_seed(0)
    x = torch.randn((rows, hidden), device="cuda", dtype=dtype)
    gamma = (torch.randn((hidden,), device="cuda", dtype=dtype) * 0.2 + 1.0).to(dtype)
    eps = 1e-6

    xf = x.float()
    gf = gamma.float()
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    ref_single = (xf * inv * gf).to(dtype)
    ref_wl = (xf * inv).to(dtype)
    ref_two = ((xf * inv).to(dtype).float() * gf).to(dtype)

    from jittor.backends.cuda.kernels.nn.rms_norm_cuda import (
        _rms_norm_cuda,
        _rms_norm_single_round_cuda,
        _rms_norm_weightless_cuda,
    )

    with torch.no_grad():
        out_single = _rms_norm_single_round_cuda(x, gamma, eps)
        out_wl = _rms_norm_weightless_cuda(x, eps)
        out_two = _rms_norm_cuda(x, gamma, eps)

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert (out_single.float() - ref_single.float()).abs().max().item() <= tol
    assert (out_wl.float() - ref_wl.float()).abs().max().item() <= tol
    assert (out_two.float() - ref_two.float()).abs().max().item() <= tol


@pytest.mark.parametrize("hidden", [1024, 1536])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_residual_and_scaled_residual_rmsnorm(hidden, dtype):
    _require_cuda()
    torch.manual_seed(1)
    norm_sr = _SingleRoundRMSNorm(hidden, eps=1e-6, with_scale=True).to(device="cuda", dtype=dtype).eval()
    norm_ve = _VarianceEpsRMSNorm(hidden, eps=1e-6).to(device="cuda", dtype=dtype).eval()
    with torch.no_grad():
        norm_sr.weight.copy_(torch.randn(hidden, device="cuda", dtype=dtype) * 0.2 + 1.0)
        norm_ve.weight.copy_(torch.randn(hidden, device="cuda", dtype=dtype) * 0.2 + 1.0)

    a = torch.randn((1, 512, hidden), device="cuda", dtype=dtype)
    b = torch.randn((1, 512, hidden), device="cuda", dtype=dtype)
    scale = torch.tensor([0.75], device="cuda", dtype=dtype)

    # Pattern 1: residual + x -> SingleRoundRMSNorm, preserving residual
    with torch.no_grad():
        sum1 = a + b
        residual_kept = sum1
        y1 = norm_sr(sum1)
        ref_sum = (a.float() + b.float()).to(dtype)
        ref_inv = torch.rsqrt(ref_sum.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        ref_y1 = (ref_sum.float() * ref_inv * norm_sr.weight.float()).to(dtype)

        # Pattern 2: (residual + x) * scale -> SingleRoundRMSNorm, preserving scaled residual
        sum2 = a + b
        sum2 *= scale
        residual_scaled_kept = sum2
        y2 = norm_sr(sum2)
        ref_scaled = (ref_sum.float() * scale.float()).to(dtype)
        ref_inv2 = torch.rsqrt(ref_scaled.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        ref_y2 = (ref_scaled.float() * ref_inv2 * norm_sr.weight.float()).to(dtype)

        # Pattern 2b: in-place `*= fp32_scale` inside torch.compile capture (layer_scalar pattern)
        scale_f32 = torch.tensor([0.75], device="cuda", dtype=torch.float32)
        seen_producers = []

        def _scaled_step(x0, x1):
            s = x0 + x1
            s *= scale_f32
            y = norm_sr(s)
            if jt.flags.keep_graph == 2:
                seen_producers.append((y._producer_name(), s._producer_name()))
            return y, s

        comp_scaled = torch.compile(_scaled_step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            y2c, res2c = comp_scaled(a, b)
        jt.sync_all(True)
        assert comp_scaled.stats.get("graph", 0) >= 1
        assert seen_producers == [("code", "code")]

        # Pattern 2c: same-dtype `*= scale` inside torch.compile capture
        seen_same = []

        def _scaled_same_step(x0, x1):
            s = x0 + x1
            s *= scale
            y = norm_sr(s)
            if jt.flags.keep_graph == 2:
                seen_same.append((y._producer_name(), s._producer_name()))
            return y, s

        comp_same = torch.compile(_scaled_same_step, mode="reduce-overhead", dynamic=False)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            y2b, residual_scaled_f32 = comp_same(a, b)
        jt.sync_all(True)
        assert comp_same.stats.get("graph", 0) >= 1
        assert seen_same == [("code", "code")]

        # Pattern 3: residual + x -> VarianceEpsRMSNorm
        sum3 = a + b
        res3 = sum3
        y3 = norm_ve(sum3)
        ref_y3 = ((ref_sum.float() * ref_inv).to(dtype).float() * norm_ve.weight.float()).to(dtype)

    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    assert (residual_kept.float() - ref_sum.float()).abs().max().item() <= tol
    assert (y1.float() - ref_y1.float()).abs().max().item() <= tol
    assert (residual_scaled_kept.float() - ref_scaled.float()).abs().max().item() <= tol
    assert (y2.float() - ref_y2.float()).abs().max().item() <= tol
    assert (residual_scaled_f32.float() - ref_scaled.float()).abs().max().item() <= tol
    assert (y2b.float() - ref_y2.float()).abs().max().item() <= tol
    assert (res2c.float() - ref_scaled.float()).abs().max().item() <= tol
    assert (y2c.float() - ref_y2.float()).abs().max().item() <= tol
    assert (res3.float() - ref_sum.float()).abs().max().item() <= tol
    assert (y3.float() - ref_y3.float()).abs().max().item() <= tol


@pytest.mark.parametrize("act_kind", ["gelu_tanh", "silu"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_gated_mlp_fusion_and_weight_mutation_guard(act_kind, dtype):
    _require_cuda()
    torch.manual_seed(2)
    act_fn = nn.GELU(approximate="tanh") if act_kind == "gelu_tanh" else nn.SiLU()
    mlp = _StandardGatedMLP(256, 512, act_fn).to(device="cuda", dtype=dtype).eval()
    x = torch.randn((1, 128, 256), device="cuda", dtype=dtype)

    def ref_mlp(inp):
        g = F.linear(inp, mlp.gate_proj.weight)
        u = F.linear(inp, mlp.up_proj.weight)
        a = F.gelu(g, approximate="tanh") if act_kind == "gelu_tanh" else F.silu(g)
        return F.linear(a * u, mlp.down_proj.weight)

    with torch.no_grad():
        ref0 = ref_mlp(x)
        eager_out = mlp(x)
        compiled = torch.compile(mlp, mode="reduce-overhead", dynamic=False)
        for _ in range(4):
            torch.compiler.cudagraph_mark_step_begin()
            comp_out = compiled(x)
        jt.sync_all(True)

    tol = 3e-2 if dtype == torch.bfloat16 else 8e-3
    assert (eager_out.float() - ref0.float()).abs().max().item() <= tol
    assert (comp_out.float() - ref0.float()).abs().max().item() <= tol

    # Mutate gate_proj.weight in place and confirm compiled capture invalidates & reflects update
    with torch.no_grad():
        mlp.gate_proj.weight.mul_(0.5)
        ref1 = ref_mlp(x)
        torch.compiler.cudagraph_mark_step_begin()
        comp_out1 = compiled(x)
        jt.sync_all(True)
    assert (comp_out1.float() - ref1.float()).abs().max().item() <= tol


def test_cuda_dynamic_prefix_replay_and_invalidation():
    _require_cuda()
    torch.manual_seed(3)
    weight = torch.randn((32, 64), device="cuda", dtype=torch.bfloat16)

    def step(ids):
        mask = (ids == 99) | (ids == 98)
        clean = ids.clone()
        clean[mask] = 0
        emb = F.embedding(clean, weight)
        return emb.sum(dim=1)

    compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
    ids_none = torch.randint(1, 20, (1, 64), device="cuda", dtype=torch.int64)
    with torch.no_grad():
        ref_none = step(ids_none)
        for _ in range(6):
            torch.compiler.cudagraph_mark_step_begin()
            out_none = compiled(ids_none)
        jt.sync_all(True)
        assert (out_none.float() - ref_none.float()).abs().max().item() <= 2e-2
        assert compiled.stats.get("graph", 0) >= 1

        # Now feed an input with masked tokens so cub_where output extent changes
        ids_some = ids_none.clone()
        ids_some[0, 5] = 99
        ids_some[0, 12] = 98
        ref_some = step(ids_some)
        torch.compiler.cudagraph_mark_step_begin()
        out_some = compiled(ids_some)
        jt.sync_all(True)
        assert (out_some.float() - ref_some.float()).abs().max().item() <= 2e-2


class GELUTanh(nn.Module):
    def forward(self, x):
        return F.gelu(x, approximate="tanh")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_gated_mlp_gelu_tanh_module_and_wide_m1_gemv(dtype):
    _require_cuda()
    torch.manual_seed(4)
    mlp = _StandardGatedMLP(256, 512, GELUTanh()).to(device="cuda", dtype=dtype).eval()
    lm_head = nn.Linear(512, 16384, bias=False).to(device="cuda", dtype=dtype).eval()
    x_mlp = torch.randn((1, 64, 256), device="cuda", dtype=dtype)
    x_tok = torch.randn((1, 1, 512), device="cuda", dtype=dtype)

    def ref_fn():
        g = F.linear(x_mlp, mlp.gate_proj.weight)
        u = F.linear(x_mlp, mlp.up_proj.weight)
        m = F.linear(F.gelu(g, approximate="tanh") * u, mlp.down_proj.weight)
        h = F.linear(x_tok, lm_head.weight)
        return m, h

    def mod_fn():
        return mlp(x_mlp), lm_head(x_tok)

    compiled = torch.compile(mod_fn, mode="reduce-overhead", dynamic=False)
    with torch.no_grad():
        ref_m, ref_h = ref_fn()
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_m, out_h = compiled()
        jt.sync_all(True)
    tol = 3e-2 if dtype == torch.bfloat16 else 8e-3
    assert (out_m.float() - ref_m.float()).abs().max().item() <= tol
    assert (out_h.float() - ref_h.float()).abs().max().item() <= tol
    assert compiled.stats.get("graph", 0) >= 1


def test_cuda_stacked_gated_mlp_multi_input_no_folding():
    """Verify multi-layer gated MLPs never prematurely sync/fold earlier layers during capture."""
    _require_cuda()
    torch.manual_seed(5)
    layers = nn.ModuleList([
        _StandardGatedMLP(256, 512, GELUTanh()) for _ in range(3)
    ]).to(device="cuda", dtype=torch.bfloat16).eval()

    def forward(x):
        h = x
        for layer in layers:
            h = h + layer(h)
        return h

    compiled = torch.compile(forward, mode="reduce-overhead", dynamic=False)
    x1 = torch.randn((1, 64, 256), device="cuda", dtype=torch.bfloat16)
    x2 = torch.randn((1, 64, 256), device="cuda", dtype=torch.bfloat16) * 1.7 - 0.3
    with torch.no_grad():
        ref1 = forward(x1)
        ref2 = forward(x2)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out1 = compiled(x1)
        torch.compiler.cudagraph_mark_step_begin()
        out2 = compiled(x2)
        jt.sync_all(True)
    assert compiled.stats.get("graph", 0) >= 1
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import _GATED_WEIGHT_CACHE
    for layer in layers:
        assert (id(layer.gate_proj.weight), id(layer.up_proj.weight)) in _GATED_WEIGHT_CACHE
    assert (out1.float() - ref1.float()).abs().max().item() <= 8e-2
    assert (out2.float() - ref2.float()).abs().max().item() <= 8e-2
    # Must reflect the new input x2 rather than returning stale folded activations from x1
    assert (out2.float() - out1.float()).abs().max().item() > 1.0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_linear_gelu_strided_row_mul_parity(dtype):
    """Verify 128-bit vectorized row-strided multiply after fused linear+gelu_tanh."""
    _require_cuda()
    torch.manual_seed(6)
    gate = nn.Linear(1536, 256, bias=False).to(device="cuda", dtype=dtype).eval()
    x = torch.randn((1, 512, 1536), device="cuda", dtype=dtype)
    bank = torch.randn((1, 512, 7, 256), device="cuda", dtype=dtype)

    def step(inp, b):
        h = F.gelu(gate(inp), approximate="tanh")
        return h * b[:, :, 3, :]

    compiled = torch.compile(step, mode="reduce-overhead", dynamic=False)
    with torch.no_grad():
        ref = step(x, bank)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out = compiled(x, bank)
        jt.sync_all(True)
    assert compiled.stats.get("graph", 0) >= 1
    rtol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    atol = 2e-2 if dtype == torch.bfloat16 else 5e-3
    np.testing.assert_allclose(out.float().cpu().numpy(), ref.float().cpu().numpy(), rtol=rtol, atol=atol)


def test_cuda_unpublished_gated_mlp_first_call_packs():
    """Verify gated MLPs discovered on their very first compiled call (without prior eager forward) prepack weights."""
    _require_cuda()
    torch.manual_seed(7)
    layers = nn.ModuleList([
        _StandardGatedMLP(256, 512, GELUTanh()) for _ in range(2)
    ]).to(device="cuda", dtype=torch.bfloat16).eval()

    def forward(x):
        h = x
        for layer in layers:
            h = h + layer(h)
        return h

    compiled = torch.compile(forward, mode="reduce-overhead", dynamic=False)
    x = torch.randn((1, 64, 256), device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        # Intentionally invoke compiled(x) BEFORE any eager forward(x) call so
        # layers are unpublished during warmup 0 discovery.
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out = compiled(x)
        jt.sync_all(True)
        ref = forward(x)
        jt.sync_all(True)
    assert compiled.stats.get("graph", 0) >= 1
    from jittor.backends.cuda.kernels.cublas.lt_linear_cuda import _GATED_WEIGHT_CACHE
    for layer in layers:
        assert (id(layer.gate_proj.weight), id(layer.up_proj.weight)) in _GATED_WEIGHT_CACHE
    assert (out.float() - ref.float()).abs().max().item() <= 8e-2


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_scale", [False, True])
def test_cuda_sandwich_rmsnorm_fusion(dtype, with_scale):
    """Verify post-norm + residual [+ scalar] + pre-norm fuses into a single sandwich RMSNorm kernel."""
    _require_cuda()
    torch.manual_seed(8)
    from jittor.backends.cuda.kernels.nn.rms_norm_cuda import _rms_norm_single_round_cuda
    hidden = 1536
    post_w = (torch.randn(hidden, device="cuda", dtype=dtype) * 0.2 + 1.0).detach()
    pre_norm = _SingleRoundRMSNorm(hidden, eps=1e-6, with_scale=True).to(device="cuda", dtype=dtype).eval()
    with torch.no_grad():
        pre_norm.weight.copy_(torch.randn(hidden, device="cuda", dtype=dtype) * 0.2 + 1.0)
    raw_x = torch.randn((1, 128, hidden), device="cuda", dtype=dtype)
    residual = torch.randn((1, 128, hidden), device="cuda", dtype=dtype)
    scale = torch.tensor([0.85], device="cuda", dtype=torch.float32)

    seen_producers = []

    class _SandwichBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.pre_norm = pre_norm

        def forward(self, rx, res):
            h = _rms_norm_single_round_cuda(rx, post_w, 1e-6)
            h = res + h
            if with_scale:
                h *= scale
            kept = h
            y = self.pre_norm(h)
            if jt.flags.keep_graph == 2:
                seen_producers.append((y._producer_name(), kept._producer_name()))
            return y, kept

    block = _SandwichBlock().eval()
    compiled = torch.compile(lambda rx, res: block(rx, res), mode="reduce-overhead", dynamic=False)
    with torch.no_grad():
        p_inv = torch.rsqrt(raw_x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        p_out = (raw_x.float() * p_inv * post_w.float()).to(dtype)
        ref_res = (residual.float() + p_out.float()).to(dtype)
        if with_scale:
            ref_res = (ref_res.float() * scale.float()).to(dtype)
        r_inv = torch.rsqrt(ref_res.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        ref_y = (ref_res.float() * r_inv * pre_norm.weight.float()).to(dtype)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_y, out_res = compiled(raw_x, residual)
        jt.sync_all(True)

    assert compiled.stats.get("graph", 0) >= 1
    assert seen_producers == [("code", "code")]
    tol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    assert (out_res.float() - ref_res.float()).abs().max().item() <= tol
    assert (out_y.float() - ref_y.float()).abs().max().item() <= tol


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_cuda_post_norm_residual_before_linear_fusion(dtype):
    """Verify res + post_norm(x) consumed by a biasless Linear fuses into fused_rms_norm_add."""
    _require_cuda()
    torch.manual_seed(9)
    from jittor.backends.cuda.kernels.nn.rms_norm_cuda import _rms_norm_single_round_cuda
    hidden = 1536
    post_w = (torch.randn(hidden, device="cuda", dtype=dtype) * 0.2 + 1.0).detach()
    proj = nn.Linear(hidden, 256, bias=False).to(device="cuda", dtype=dtype).eval()
    raw_x = torch.randn((1, 128, hidden), device="cuda", dtype=dtype)
    residual = torch.randn((1, 128, hidden), device="cuda", dtype=dtype)

    seen_producers = []

    class _PostNormLinearBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = proj

        def forward(self, rx, res):
            h = _rms_norm_single_round_cuda(rx, post_w, 1e-6)
            h = res + h
            kept = h
            y = self.proj(h)
            if jt.flags.keep_graph == 2:
                seen_producers.append(kept._producer_name())
            return y, kept

    block = _PostNormLinearBlock().eval()
    compiled = torch.compile(lambda rx, res: block(rx, res), mode="reduce-overhead", dynamic=False)
    with torch.no_grad():
        p_inv = torch.rsqrt(raw_x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        p_out = (raw_x.float() * p_inv * post_w.float()).to(dtype)
        ref_res = (residual.float() + p_out.float()).to(dtype)
        ref_y = F.linear(ref_res, proj.weight)
        for _ in range(5):
            torch.compiler.cudagraph_mark_step_begin()
            out_y, out_res = compiled(raw_x, residual)
        jt.sync_all(True)

    assert compiled.stats.get("graph", 0) >= 1
    assert seen_producers == ["code"]
    tol = 3e-2 if dtype == torch.bfloat16 else 8e-3
    assert (out_res.float() - ref_res.float()).abs().max().item() <= tol
    assert (out_y.float() - ref_y.float()).abs().max().item() <= tol
