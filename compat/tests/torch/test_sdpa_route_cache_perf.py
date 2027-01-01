"""Torch SDPA caches decisions only, never operands or results."""
import gc
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest
import jittor as jt
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from _helpers import capability
from jittor._core.var import placement_scope_like
from jittor._runtime import dispatch
from jittor._runtime.dispatch import override_kernel
from jittor.compat import diagnostics
from jittor.compat.shim.backends import flash_attention as flash
from jittor.compat.shim.backends.flash_attention import hopper_fa3
from jittor.compat.torch.installers.nn import attention


sdpa = torch.nn.functional.scaled_dot_product_attention


@pytest.fixture(autouse=True)
def isolated_stats():
    owner = attention.jt
    saved = diagnostics.sdpa_flash_stats(owner)
    # Native dispatch leaves the last successful implementation in these
    # shared slots. A test override can close over its sentinel tensor.
    slots = (attention._NATIVE_LAST_FUSED, attention._NATIVE_LAST_GROUPED,
             attention._LAST_MISS)
    previous = [slot[0] for slot in slots]
    diagnostics.set_sdpa_flash_stats(
        {"hits": 0, "misses": {}, "casts": {}, "backend": None}, owner=owner)
    try:
        yield
    finally:
        for slot, value in zip(slots, previous):
            slot[0] = value
        diagnostics.set_sdpa_flash_stats(saved, owner=owner)
        gc.collect()


@pytest.fixture
def routes(monkeypatch):
    capability.require_accelerator("cuda")
    from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda, fused_attention_f32_cuda
    monkeypatch.setattr(fused_attention_f32_cuda, "_LAST_MASK", [None] * 4)
    monkeypatch.setattr(cudnn_attention_cuda, "_MASK_TERMS", [])
    monkeypatch.setattr(attention, "_ROUTES", {})
    monkeypatch.delenv("JITTOR_EFFICIENT_ATTN_SRC", raising=False)
    monkeypatch.setenv("JITTOR_FLASH_ATTN_JITTOR", "0")
    monkeypatch.setenv("JITTOR_TORCH_INFERENCE", "0")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_CAST_FLOAT32", "0")
    for name in ("JITTOR_FLASH_ATTN_JITTOR_REQUIRED", "JITTOR_FLASHATTN_JITTOR_REQUIRED",
                 "JITTOR_FLASH_ATTN_REQUIRED"):
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_HEAD_DIMS", "64")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_DTYPES", "fp16,bf16")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES", "1000000")
    with jt.flag_scope(use_cuda=1, amp_reg=0, backend_fallback="error"), mock.patch.object(
            attention, "_try_flash_scaled_dot_product_attention",
            wraps=attention._try_flash_scaled_dot_product_attention) as walk:
        try:
            yield walk
        finally:
            walk.reset_mock()


@pytest.fixture
def cached_routes(routes):
    if attention._architecture(tuple(jt.flags.cuda_archs))[0]:
        pytest.skip("requires automatic inference caching below SM90")
    return routes


def _ones(length=1, dtype=torch.bfloat16, dim=64, heads=2):
    return torch.ones((1, heads, length, dim), device="cuda", dtype=dtype)


def test_decode_replays_miss_on_live_values_and_observes_loader_token(routes, monkeypatch):
    if attention._architecture(tuple(jt.flags.cuda_archs))[0]:
        pytest.skip("pre-Hopper decode route")
    token = mock.Mock(return_value=(1, 2, 3))
    monkeypatch.setattr(flash, "backend_cache_token", token)
    monkeypatch.setattr(flash, "known_unavailable", lambda *args: False)
    loader = mock.Mock(return_value=(None, None))
    monkeypatch.setattr(flash, "load_backend_for", loader)
    stats = attention._sdpa_flash_stats()
    before = stats["misses"].get("no_backend", 0)
    hits = stats["hits"]
    with torch.no_grad(), mock.patch.object(
            hopper_fa3, "sdpa_fwd_graph", side_effect=AssertionError("unexpected FA3")):
        q = _ones()
        for value in (1, 3):
            out = sdpa(q, q, q * value)
            assert out.device.type == "cuda"
            np.testing.assert_array_equal(out.float().cpu().numpy(), value)
        assert routes.call_count == loader.call_count == 1
        assert stats["misses"]["no_backend"] == before + 2
        assert stats["hits"] == hits
        token.return_value = (1, 2, 4)
        sdpa(q, q, q).sync()
        assert routes.call_count == loader.call_count == 2
        monkeypatch.setenv("JITTOR_TORCH_INFERENCE", "1")
        sdpa(q, q, q).sync()
        sdpa(q, q, q).sync()
        assert routes.call_count == loader.call_count == 3
        monkeypatch.setenv("JITTOR_FLASH_ATTN_JITTOR_REQUIRED", "1")
        with pytest.raises(RuntimeError, match="REQUIRED"):
            sdpa(q, q, q)


def test_decode_respects_explicit_policy_and_registered_hook(cached_routes):
    routes = cached_routes
    with torch.no_grad():
        q, kv = _ones(), _ones(128)
        for _ in range(2):
            out = sdpa(q, kv, kv)
            np.testing.assert_array_equal(out.float().cpu().numpy(), 1.)
        assert routes.call_count == 0
        with sdpa_kernel([]), pytest.raises(RuntimeError, match="No viable backend for scaled_dot_product_attention"):
            sdpa(q, kv, kv)
        sdpa(q, q, q).sync()
        with sdpa_kernel(SDPBackend.MATH):
            sdpa(q, q, q).sync()
        assert routes.call_count == 1
        sentinel = q * 7
        with override_kernel("nn.scaled_dot_product_attention", "cuda",
                             lambda *a, **kw: sentinel):
            assert sdpa(q, q, q) is sentinel
        np.testing.assert_array_equal(sdpa(q, q, q).float().cpu().numpy(), 1.)
        assert routes.call_count == 3


def test_grad_mode_cast_accounting_and_threshold(routes, monkeypatch):
    if attention._architecture(tuple(jt.flags.cuda_archs))[0]:
        pytest.skip("pre-Hopper provider selection")
    q = _ones(dtype=torch.float32)
    stats = attention._sdpa_flash_stats()
    casts = stats["casts"].get("float32_to_bfloat16", 0)
    with torch.no_grad():
        for _ in range(2):
            sdpa(q, q, q).sync()
        assert routes.call_count == 1
        monkeypatch.setenv("JITTOR_FLASH_ATTN_CAST_FLOAT32", "bf16")
        # First provider discovery may itself advance the loader token.
        sdpa(q, q, q).sync()
        sdpa(q, q, q).sync()
        walks = routes.call_count
        sdpa(q, q, q).sync()
        assert routes.call_count == walks
        assert stats["casts"]["float32_to_bfloat16"] == casts + 3
    # A cold training graph may compile on first sync, advancing the
    # environment epoch. Verify the transition before measuring reuse.
    sdpa(q, q, q).sync()
    assert routes.call_count == walks + 1
    assert stats["misses"]["short_training_math"] == 1
    attention._ROUTES.clear()
    before = stats["misses"]["short_training_math"]
    walks = routes.call_count
    for _ in range(2):
        sdpa(q, q, q).sync()
    assert routes.call_count == walks + 1
    assert stats["misses"]["short_training_math"] == before + 2
    monkeypatch.setenv("JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES", "0")
    sdpa(q, q, q).sync()
    assert routes.call_count == walks + 2
    assert stats["misses"]["short_training_math"] == before + 2


def test_cache_key_and_capacity(routes, monkeypatch):
    monkeypatch.setattr(attention, "_architecture", lambda archs: (False, False))
    with torch.no_grad():
        q = _ones(dtype=torch.float32, dim=4)
        for options in ({}, {"is_causal": True}, {"scale": .5}, {"enable_gqa": True}):
            sdpa(q, q, q, **options).sync()
            sdpa(q, q, q, **options).sync()
        assert routes.call_count == 4
        sdpa(q, q, q, _causal_alignment="bottom_right").sync()
        assert routes.call_count == 5
        with jt.flag_scope(use_cuda=0):
            cpu = torch.ones((1, 2, 1, 4), device="cpu")
            assert sdpa(cpu, cpu, cpu).device.type == "cpu"
        assert routes.call_count == 6
        for i in range(260):
            sdpa(q, q, q, scale=float(i + 1)).sync()
        assert len(attention._ROUTES) == 256


def test_cpu_policy_is_live_and_never_uses_cuda_route(monkeypatch):
    monkeypatch.setattr(attention, "_ROUTES", {})
    with jt.flag_scope(use_cuda=0), torch.no_grad():
        q = torch.ones((1, 2, 1, 64), device="cpu")
        for _ in range(2):
            out = sdpa(q, q, q)
            assert out.device.type == "cpu"
            np.testing.assert_array_equal(out.numpy(), 1.)
        with sdpa_kernel([]), pytest.raises(RuntimeError, match="No viable backend for scaled_dot_product_attention"):
            sdpa(q, q, q)
        assert not attention._ROUTES


def test_cached_mask_reads_new_values_and_short_square_keeps_stats(routes, monkeypatch):
    if attention._architecture(tuple(jt.flags.cuda_archs))[0]:
        pytest.skip("pre-Hopper provider selection")
    stats = attention._sdpa_flash_stats()
    with torch.no_grad():
        q = _ones(4, dtype=torch.float32)
        v = torch.arange(4, device="cuda", dtype=torch.float32).reshape(1, 1, 4, 1) * q
        masks = [torch.tensor([[i == j for i in range(4)]] * 4, device="cuda")
                 for j in (1, 3)]
        before = stats["misses"].get("mask", 0)
        for mask, expected in zip(masks, (1., 3.)):
            out = sdpa(q, q, v, attn_mask=mask)
            np.testing.assert_allclose(out.cpu().numpy(), expected)
        assert routes.call_count == 1
        assert stats["misses"]["mask"] == before + 2

        monkeypatch.setenv("JITTOR_TORCH_INFERENCE", "1")
        q = _ones(16, dtype=torch.float16, heads=12)
        before = stats["misses"].get("short_square_math", 0)
        for _ in range(2):
            sdpa(q, q, q).sync()
        assert routes.call_count == 2
        assert stats["misses"]["short_square_math"] == before + 2


def test_inference_only_provider_rejection_is_training_specific(routes, monkeypatch):
    if attention._architecture(tuple(jt.flags.cuda_archs))[0]:
        pytest.skip("pre-Hopper provider selection")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES", "0")
    monkeypatch.setenv("JITTOR_TORCH_INFERENCE", "1")
    backend = SimpleNamespace(_flashattn_jittor_training=False,
                              flash_attn_func=lambda q, k, v, *args: v)
    loader = mock.Mock(return_value=(backend, None))
    monkeypatch.setattr(flash, "load_backend_for", loader)
    monkeypatch.setattr(flash, "backend_publication_token", lambda module: None)
    monkeypatch.setattr(flash, "backend_name", lambda: "inference_only")
    q = _ones()
    stats = attention._sdpa_flash_stats()
    before = stats["misses"].get("no_training_backend", 0)
    hits = stats["hits"]
    for _ in range(2):
        sdpa(q, q, q).sync()
    assert routes.call_count == loader.call_count == 1
    assert stats["misses"]["no_training_backend"] == before + 2
    with torch.no_grad():
        sdpa(q, q, q).sync()
    assert loader.call_count == 2
    assert stats["hits"] == hits + 1 and stats["backend"] == "inference_only"

def test_fused_predicate_checks_live_inputs(routes):
    first = _ones(4, torch.float32)
    second = _ones(4, torch.float32)
    sentinel = first * 7

    def supports(q, k, v, **kwargs):
        return q is first

    with override_kernel("nn.fused_attention", "cuda", lambda *a, **kw: sentinel,
                         supports=supports):
        assert sdpa(first, first, first) is sentinel
        out = sdpa(second, first, first)
        assert out is not sentinel
        np.testing.assert_array_equal(out.cpu().numpy(), 1.)


@pytest.mark.parametrize("grouped", [False, True])
def test_fused_signature_matches_native(cached_routes, grouped):
    def strict(q, k, v, *, attn_mask, dropout_p, is_causal, scale):
        assert attn_mask is None and dropout_p == 0 and not is_causal and scale == .5
        return q

    op = "nn.fused_attention_gqa" if grouped else "nn.fused_attention"
    q = _ones(4, torch.float32, heads=4)
    kv = _ones(4, torch.float32, heads=2) if grouped else q
    with override_kernel(op, "cuda", strict):
        for _ in range(2):
            assert sdpa(q, kv, kv, enable_gqa=grouped, scale=.5) is q
    assert cached_routes.call_count == 1


def test_hook_follows_ambient_placement_within_generation(routes):
    q = _ones(dtype=torch.float32)
    sentinel = q * 7
    with torch.no_grad(), override_kernel("nn.scaled_dot_product_attention", "cuda",
                                          lambda *a, **kw: sentinel):
        generation = dispatch.generation
        with placement_scope_like(torch.ones(1, device="cpu"), prefer_reference=True):
            assert dispatch.dispatch_context().backend == "cpu"
            assert dispatch.dispatch_context(q).backend == "cuda"
            assert sdpa(q, q, q) is not sentinel
        assert dispatch.generation == generation
        assert dispatch.dispatch_context().backend == "cuda"
        assert sdpa(q, q, q) is sentinel


def test_restricted_default_decode_stays_restricted(cached_routes):
    routes = cached_routes
    q = _ones(dtype=torch.float32)
    impl = attention._get_default_sdpa_decode_impl()
    with torch.no_grad(), override_kernel("nn.sdpa_decode", "cuda", impl,
                                          supports=lambda *a, **kw: False), \
            override_kernel("nn.fused_attention", "cuda", None), \
            mock.patch.object(attention, "_FAST_SDPA_DECODE",
                              side_effect=AssertionError("restricted decode")):
        for _ in range(2):
            np.testing.assert_array_equal(sdpa(q, q, q).cpu().numpy(), 1.)
    assert routes.call_count == 1


def test_hopper_cudnn_keeps_inputs_precision_and_stats(routes, monkeypatch):
    monkeypatch.setattr(attention, "_architecture", lambda archs: (True, False))
    q, kv = _ones(4, heads=4), _ones(4)
    calls = []

    def cudnn(query, key, value, **kwargs):
        assert query is q and key is kv and value is kv
        calls.append(kwargs)
        return query

    stats = attention._sdpa_flash_stats()
    before = dict(stats["misses"])
    with torch.no_grad(), override_kernel("nn.cudnn_attention", "cuda", cudnn):
        for _ in range(2):
            assert sdpa(q, kv, kv, enable_gqa=True, scale=.25) is q
    assert calls == [dict(attn_mask=None, dropout_p=0., is_causal=False, scale=.25,
                          enable_gqa=True, allow_reduced_precision=True)] * 2
    assert stats["misses"] == before
    assert routes.call_count == 0


def test_sm90_inference_bypasses_cache(routes, monkeypatch):
    monkeypatch.setattr(attention, "_architecture", lambda archs: (True, True))
    q = _ones(dtype=torch.float32)
    with torch.no_grad():
        for _ in range(2):
            sdpa(q, q, q).sync()
    assert routes.call_count == 2
    assert not attention._ROUTES


def test_packed_qkv_uses_live_storage_on_replay(cached_routes):
    routes = cached_routes
    rng = np.random.default_rng(919)
    with torch.no_grad():
        for _ in range(2):
            packed = rng.normal(0, .25, (1, 8, 3, 2, 32)).astype("float32")
            q, k, v = torch.tensor(packed, device="cuda").permute(2, 0, 3, 1, 4).unbind(0)
            result = sdpa(q, k, v)
            qa, ka, va = packed.transpose(2, 0, 3, 1, 4)
            logits = qa @ ka.swapaxes(-1, -2) / np.sqrt(32)
            probs = np.exp(logits - logits.max(-1, keepdims=True))
            expected = (probs / probs.sum(-1, keepdims=True)) @ va
            np.testing.assert_allclose(result.cpu().numpy(), expected, atol=2e-6)
    assert routes.call_count == 1


def test_dense_then_repeated_kv_preserves_compact_dispatch(cached_routes):
    routes = cached_routes

    def repeat(t):
        return t[:, :, None, :, :].broadcast((1, 2, 2, 8, 32)).reshape((1, 4, 8, 32))

    q = _ones(8, torch.float32, 32, 4)
    kv = _ones(8, torch.float32, 32, 2)
    seen = []

    def grouped(q, k, v, **kw):
        seen.append((k.shape[1], v.shape[1]))
        return q * 3

    with torch.no_grad(), override_kernel("nn.fused_attention_gqa", "cuda", grouped):
        np.testing.assert_array_equal(sdpa(q, q, q).cpu().numpy(), 1.)
        for _ in range(2):
            out = sdpa(q, repeat(kv * 2), repeat(kv * 3))
            np.testing.assert_array_equal(out.cpu().numpy(), 3.)
    assert seen == [(2, 2), (2, 2)]
    assert routes.call_count == 1


def test_stopped_inputs_amp_and_reinstallation(cached_routes, monkeypatch):
    routes = cached_routes
    q = _ones(4, torch.float32).detach()
    assert not q.requires_grad and not jt.flags.no_grad

    def pair():
        for _ in range(2):
            out = sdpa(q, q, q)
            assert not out.requires_grad
            np.testing.assert_array_equal(out.cpu().numpy(), 1.)

    pair()
    assert routes.call_count == 1
    with torch.no_grad():
        pair()
    assert routes.call_count == 2
    with jt.flag_scope(amp_reg=jt.amp_flags.keep_reduce):
        pair()
    assert routes.call_count == 4
    pair()
    assert routes.call_count == 4

    ctx = attention.get_install_context(attention.jt)
    original = ctx.state["sdpa_backend_cache"]
    monkeypatch.setitem(ctx.state, "sdpa_backend_cache", original)
    monkeypatch.setattr(ctx.jittor_module, "_torch_sdpa_flash_backend_cache", original)
    attention.install_attention(ctx)
    assert not attention._ROUTES
    assert ctx.state["sdpa_backend_cache"] is not original
    pair()
    assert routes.call_count == 5


def test_higher_priority_fused_predicate_can_take_over_on_replay(cached_routes):
    first, second = (_ones(4, torch.float32) for _ in range(2))
    sentinel = first * 5
    seen = []

    def supports(query, key, value, **kwargs):
        seen.append(query is second)
        return query is second

    def custom(query, key, value, **kwargs):
        return sentinel

    dispatch.register_kernel("nn.fused_attention", "cuda", custom,
                             supports=supports, priority=100)
    try:
        np.testing.assert_array_equal(sdpa(first, first, first).cpu().numpy(), 1.)
        assert sdpa(second, first, first) is sentinel
        assert seen == [False, True]
        assert cached_routes.call_count == 1
    finally:
        dispatch.unregister_kernel("nn.fused_attention", "cuda", custom)


@pytest.mark.parametrize("case", ["masked", "grouped", "half"])
def test_declining_fused_provider_is_invoked_once_on_replay(cached_routes, case):
    dtype = torch.float16 if case == "half" else torch.float32
    grouped = case == "grouped"
    q = _ones(4, dtype, heads=4)
    kv = _ones(4, dtype, heads=2) if grouped else q
    mask = torch.ones((4, 4), device="cuda", dtype=torch.bool) if case == "masked" else None
    sentinel = q * 5
    unexpected = q * 9
    responses = iter([sentinel, None, unexpected])
    calls = []

    def provider(*args, **kwargs):
        calls.append(len(calls))
        return next(responses)

    op = "nn.fused_attention_gqa" if grouped else "nn.fused_attention"
    with torch.no_grad(), override_kernel(op, "cuda", provider):
        assert sdpa(q, kv, kv, attn_mask=mask, enable_gqa=grouped) is sentinel
        out = sdpa(q, kv, kv, attn_mask=mask, enable_gqa=grouped)
    assert out is not sentinel and out is not unexpected
    np.testing.assert_allclose(out.float().cpu().numpy(), 1.)
    assert len(calls) == 2
    assert cached_routes.call_count == 1



def _ref_attention(q, k, v, *, is_causal=False, scale=None, enable_gqa=False):
    qa = q.float().cpu().numpy()
    ka = k.float().cpu().numpy()
    va = v.float().cpu().numpy()
    if enable_gqa and ka.shape[1] != qa.shape[1]:
        reps = qa.shape[1] // ka.shape[1]
        ka = np.repeat(ka, reps, axis=1)
        va = np.repeat(va, reps, axis=1)
    sf = (1.0 / np.sqrt(qa.shape[-1])) if scale is None else float(scale)
    logits = (qa @ ka.swapaxes(-1, -2)) * sf
    if is_causal:
        lq, lk = qa.shape[-2], ka.shape[-2]
        mask = np.triu(np.ones((lq, lk), dtype=bool), k=1)
        logits = np.where(mask, -np.inf, logits)
    logits = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    return probs @ va


def test_bf16_fp32_and_gqa_direct_routes_bypass_native_dispatch(cached_routes):
    archs = tuple(int(a) for a in getattr(jt.flags, "cuda_archs", ()) or ())
    if not archs or min(archs) < 80:
        pytest.skip("SM80+ stock BF16 MMA / FP32 encoder providers required")
    from jittor.backends.cuda.kernels.nn import flash_attention_cuda, fused_attention_f32_cuda

    rng = np.random.default_rng(2026)
    cases = (
        ("bf16_causal", (2, 4, 128, 128), (2, 4, 128, 128), torch.bfloat16,
         True, False, True, 0.25, flash_attention_cuda._bf16_mma_fa2_cuda, 2e-2),
        ("fp32_causal_nograd", (2, 4, 128, 64), (2, 4, 128, 64), torch.float32,
         True, False, True, None, flash_attention_cuda._lazy_fast_encoder_attention_cuda, 2e-4),
        ("fp32_causal_default_grad", (2, 4, 128, 64), (2, 4, 128, 64), torch.float32,
         True, False, False, None, flash_attention_cuda._lazy_fast_encoder_attention_cuda, 2e-4),
        ("fp32_noncausal_default_grad", (2, 4, 128, 64), (2, 4, 128, 64), torch.float32,
         False, False, False, 0.15, flash_attention_cuda._lazy_fast_encoder_attention_cuda, 2e-4),
        ("bf16_gqa_causal", (2, 4, 128, 128), (2, 2, 128, 128), torch.bfloat16,
         True, True, True, None, flash_attention_cuda._bf16_mma_fa2_gqa_cuda, 2e-2),
    )
    for (name, q_shape, kv_shape, dtype, is_causal, enable_gqa, use_no_grad,
         scale, expected_kernel, atol) in cases:
        q = torch.tensor(rng.normal(0, 0.5, q_shape).astype("float32"), device="cuda", dtype=dtype)
        k = torch.tensor(rng.normal(0, 0.5, kv_shape).astype("float32"), device="cuda", dtype=dtype)
        v_base = torch.tensor(rng.normal(0, 0.5, kv_shape).astype("float32"), device="cuda", dtype=dtype)
        q.sync(); k.sync(); v_base.sync()
        ctx = torch.no_grad() if use_no_grad else torch.enable_grad()
        with ctx:
            sdpa(q, k, v_base, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa).sync()
        attention._ROUTES.clear()
        with ctx, mock.patch.object(
                attention, "_native_scaled_dot_product_attention",
                wraps=attention._native_scaled_dot_product_attention) as native_walk:
            for mult in (1.0, 2.0, -0.5):
                v = v_base * mult
                if mult == 2.0:
                    v.sync()
                out = sdpa(q, k, v, is_causal=is_causal, scale=scale, enable_gqa=enable_gqa)
                expected = _ref_attention(q, k, v, is_causal=is_causal, scale=scale,
                                          enable_gqa=enable_gqa)
                np.testing.assert_allclose(out.float().cpu().numpy(), expected, atol=atol, rtol=atol)
            assert native_walk.call_count == 1, name
            assert len(attention._ROUTES) == 1, name
            assert next(iter(attention._ROUTES.values()))[2] is expected_kernel, name

    # Gradient-bearing FP32 direct replay (specialized d=64 range) keeps live autograd.
    q_np = rng.normal(0, 0.5, (1, 2, 16, 64)).astype("float32")
    k_np = rng.normal(0, 0.5, (1, 2, 16, 64)).astype("float32")
    v_np = rng.normal(0, 0.5, (1, 2, 16, 64)).astype("float32")
    qw = torch.tensor(q_np, device="cuda", requires_grad=True)
    kw = torch.tensor(k_np, device="cuda", requires_grad=True)
    vw = torch.tensor(v_np, device="cuda", requires_grad=True)
    sdpa(qw, kw, vw, is_causal=True).sum().backward()
    attention._ROUTES.clear()
    grads = []
    with mock.patch.object(
            attention, "_native_scaled_dot_product_attention",
            wraps=attention._native_scaled_dot_product_attention) as native_walk:
        for mult in (1.0, 2.5):
            qg = torch.tensor(q_np, device="cuda", requires_grad=True)
            kg = torch.tensor(k_np, device="cuda", requires_grad=True)
            vg = torch.tensor(v_np * mult, device="cuda", requires_grad=True)
            qg.sync(); kg.sync(); vg.sync()
            out = sdpa(qg, kg, vg, is_causal=True)
            out.sum().backward()
            grads.append(qg.grad.cpu().numpy())
        assert native_walk.call_count == 1
        assert len(attention._ROUTES) == 1
        assert next(iter(attention._ROUTES.values()))[2] is fused_attention_f32_cuda._fused_attention_f32
    np.testing.assert_allclose(grads[1], grads[0] * 2.5, atol=1e-4, rtol=1e-4)


def test_stock_fused_route_guards_dynamic_fp16_rope_and_extra_sdpa_kernel(cached_routes):
    # FP16 d=64 window where short_attention_cuda inspects pending RoPE producers:
    # b=2, h=16, lq=lk=64 -> b*h*((lq+63)//64) == 32 >= 32 and lq < 256.
    attention._ROUTES.clear()
    q = torch.ones((2, 16, 64, 64), device="cuda", dtype=torch.float16)
    with torch.no_grad():
        out = sdpa(q, q, q)
        np.testing.assert_allclose(out.float().cpu().numpy(), 1.0, atol=1e-2)
    assert len(attention._ROUTES) == 1
    assert next(iter(attention._ROUTES.values()))[2] is None

    # A custom lower-priority nn.scaled_dot_product_attention kernel must disable
    # direct fused caching so native dispatch still consults it.
    attention._ROUTES.clear()
    q32 = torch.ones((2, 4, 128, 64), device="cuda", dtype=torch.float32)
    sentinel = q32 * 9.0
    seen = []

    def custom_sdpa(query, key, value, **kwargs):
        seen.append(1)
        return sentinel if len(seen) >= 2 else None

    dispatch.register_kernel("nn.scaled_dot_product_attention", "cuda",
                             custom_sdpa, priority=-100)
    try:
        with torch.no_grad():
            first = sdpa(q32, q32, q32, is_causal=True)
            np.testing.assert_allclose(first.cpu().numpy(), 1.0, atol=1e-3)
            assert len(attention._ROUTES) == 1
            assert next(iter(attention._ROUTES.values()))[2] is None
            second = sdpa(q32, q32, q32, is_causal=True)
            assert second is sentinel
            assert len(seen) == 2
    finally:
        dispatch.unregister_kernel("nn.scaled_dot_product_attention", "cuda",
                                   custom_sdpa)


def test_unhashable_custom_callables_and_cold_classification_are_safe(cached_routes):
    import sys

    class UnhashableCallable:
        __hash__ = None

        def __init__(self, result):
            self.result = result

        def __call__(self, *args, **kwargs):
            return self.result

    q = _ones(8, torch.float32, dim=64, heads=4)
    kv = _ones(8, torch.float32, dim=64, heads=2)
    q.sync(); kv.sync()

    # Unhashable custom implementation on both ordinary and grouped ops.
    for op, k_in, grouped in (("nn.fused_attention", q, False),
                              ("nn.fused_attention_gqa", kv, True)):
        impl = UnhashableCallable(q * 3.0)
        attention._ROUTES.clear()
        with torch.no_grad(), override_kernel(op, "cuda", impl):
            out = sdpa(q, k_in, k_in, enable_gqa=grouped)
            np.testing.assert_allclose(out.cpu().numpy(), 3.0)
            assert len(attention._ROUTES) == 1
            assert next(iter(attention._ROUTES.values()))[2] is None

    # Unhashable declining higher-priority predicate on both ops.
    for op, k_in, grouped in (("nn.fused_attention", q, False),
                              ("nn.fused_attention_gqa", kv, True)):
        pred = UnhashableCallable(False)
        impl = UnhashableCallable(q * 5.0)
        attention._ROUTES.clear()
        dispatch.register_kernel(op, "cuda", impl, supports=pred, priority=100)
        try:
            with torch.no_grad():
                out = sdpa(q, k_in, k_in, enable_gqa=grouped)
                np.testing.assert_allclose(out.cpu().numpy(), 1.0, atol=1e-4)
                assert len(attention._ROUTES) == 1
                assert next(iter(attention._ROUTES.values()))[2] is None
        finally:
            dispatch.unregister_kernel(op, "cuda", impl)

    # Cold classification must not import efficient_attention_cuda or mutate generation.
    saved = sys.modules.pop("jittor.backends.cuda.kernels.nn.efficient_attention_cuda", None)
    try:
        gen_before = dispatch.generation
        attention._ROUTES.clear()
        with torch.no_grad():
            sdpa(q, q, q).sync()
        assert dispatch.generation == gen_before
        assert "jittor.backends.cuda.kernels.nn.efficient_attention_cuda" not in sys.modules
    finally:
        if saved is not None:
            sys.modules["jittor.backends.cuda.kernels.nn.efficient_attention_cuda"] = saved


def test_short_square_math_preserves_dynamic_native_flash_bridge(cached_routes, monkeypatch):
    q = _ones(16, torch.float16, dim=64, heads=12)
    q.sync()
    with torch.no_grad():
        sdpa(q, q, q).sync()
    monkeypatch.setenv("JITTOR_TORCH_INFERENCE", "1")
    monkeypatch.setenv("JITTOR_FLASH_ATTN_JITTOR", "1")
    cached_routes.reset_mock()
    calls = []

    def dynamic_flash(qd, kd, vd, *args):
        calls.append(len(calls))
        if len(calls) == 1:
            return None
        return vd * 7.0

    fake_backend = SimpleNamespace(flash_attn_func=dynamic_flash)
    monkeypatch.setattr(flash, "enabled", lambda: True)
    monkeypatch.setattr(flash, "required", lambda: False)
    monkeypatch.setattr(flash, "known_unavailable", lambda *a: False)
    monkeypatch.setattr(flash, "load_backend_for", lambda *a: (fake_backend, None))

    attention._ROUTES.clear()
    with torch.no_grad():
        first = sdpa(q, q, q)
        np.testing.assert_allclose(first.float().cpu().numpy(), 1.0, atol=1e-2)
        assert len(attention._ROUTES) == 1
        assert next(iter(attention._ROUTES.values()))[2] is None
        second = sdpa(q, q, q)
        np.testing.assert_allclose(second.float().cpu().numpy(), 7.0, atol=1e-2)
        assert len(calls) == 2
        assert cached_routes.call_count == 1


def test_route_cache_prunes_obsolete_epoch_entries_at_capacity(cached_routes, monkeypatch):
    q = _ones(8, torch.float32, dim=64, heads=2)
    q.sync()
    with torch.no_grad():
        sdpa(q, q, q).sync()
    cached_routes.reset_mock()
    # Fill capacity with 256 stale entries from an older generation/epoch.
    attention._ROUTES.clear()
    for i in range(256):
        attention._ROUTES[("stale", i, -1, -1, None)] = ("dtype", None, None)
    assert len(attention._ROUTES) == 256
    with torch.no_grad():
        sdpa(q, q, q).sync()
        sdpa(q, q, q).sync()
    assert len(attention._ROUTES) == 1
    assert cached_routes.call_count == 1


def test_remember_route_concurrent_pruning_and_capacity_bound(monkeypatch):
    import threading

    monkeypatch.setattr(attention, "_ROUTES", {})
    tok = (1, 2, 3)
    monkeypatch.setattr(
        attention, "_flash_loader",
        lambda: SimpleNamespace(backend_cache_token=lambda: tok))
    gen = attention._dispatch_module.generation
    epoch = attention._env_state["epoch"]
    errors = []

    # 1. Simultaneous stale pruning from 256 obsolete entries raises no errors.
    for _ in range(50):
        with attention._ROUTES_LOCK:
            attention._ROUTES.clear()
            for i in range(256):
                attention._ROUTES[("stale", i, gen - 1, epoch - 1, None)] = ("dtype", None, None)
        gate = threading.Barrier(2)

        def prune_worker(idx):
            try:
                gate.wait()
                assert attention._remember_route(
                    ("live", idx, gen, epoch, (1, 2, 3)), ("dtype", None, None))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=prune_worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert len(attention._ROUTES) == 2

    # 2. Simultaneous admission at size 255 strictly preserves the 256 cap.
    for _ in range(50):
        with attention._ROUTES_LOCK:
            attention._ROUTES.clear()
            for i in range(255):
                attention._ROUTES[("live", i, gen, epoch, (1, 2, 3))] = ("dtype", None, None)
        gate = threading.Barrier(2)

        def admit_worker(idx):
            try:
                gate.wait()
                attention._remember_route(("live", 255 + idx, gen, epoch, (1, 2, 3)),
                                          ("dtype", None, None))
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=admit_worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        assert len(attention._ROUTES) == 256

    # 3. A delayed stale writer (generation, epoch, OR loader token) must NOT
    #    evict current-state entries.
    with attention._ROUTES_LOCK:
        attention._ROUTES.clear()
        for i in range(256):
            attention._ROUTES[("live", i, gen, epoch, tok)] = ("dtype", None, None)
    assert not attention._remember_route(
        ("stale_late", 0, gen - 1, epoch, tok), ("dtype", None, None))
    assert not attention._remember_route(
        ("stale_epoch", 0, gen, epoch - 1, tok), ("dtype", None, None))
    assert not attention._remember_route(
        ("stale_token", 0, gen, epoch, (1, 2, 2)), ("dtype", None, None))
    assert len(attention._ROUTES) == 256
    assert all(k[-3:] == (gen, epoch, tok) for k in attention._ROUTES)


def test_overlapping_calls_never_poison_route_cache_miss_or_kernel(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(attention, "_ROUTES", {})
    monkeypatch.setattr(
        attention, "_flash_loader",
        lambda: SimpleNamespace(backend_cache_token=lambda: (1, 2, 3)))
    policy_flags = [True, True, True, True]
    monkeypatch.setattr(attention, "_get_cuda_backends", lambda: SimpleNamespace(
        flash_sdp_enabled=lambda: policy_flags[0],
        mem_efficient_sdp_enabled=lambda: policy_flags[1],
        math_sdp_enabled=lambda: policy_flags[2],
        cudnn_sdp_enabled=lambda: policy_flags[3],
    ))
    monkeypatch.setattr(attention, "_architecture", lambda archs: (False, False))
    monkeypatch.setattr(attention, "_REGISTRY_HOOKS", None)
    monkeypatch.setattr(attention, "_backend_hooks",
                        SimpleNamespace(acl_scaled_dot_product_attention=None))
    monkeypatch.setattr(attention, "_jittor_dtype_name", lambda dt: str(dt))
    monkeypatch.setattr(attention, "_output_requires_grad", lambda *args: False)
    monkeypatch.setattr(
        attention, "_route_key",
        lambda q, k, *args: (
            q.dtype, q.shape, k.shape,
            attention._dispatch_module.generation,
            attention._env_state["epoch"],
            (1, 2, 3),
        ),
    )

    def make_tensor(dtype, shape=(1, 4, 128, 64), *, finished=True):
        return SimpleNamespace(
            shape=shape, dtype=dtype, is_finished=finished, device_id=3,
            _producer_name=lambda: "" if finished else "clone",
        )

    def enc_supports(q, k, v, **kw):
        return q.shape == (1, 4, 128, 64)

    def enc_kernel(*args, **kw):
        return "encoder"

    def f32_supports(q, k, v, **kw):
        return q.shape == (1, 4, 64, 64)

    def f32_kernel(*args, **kw):
        return "f32"

    def gqa_supports(q, k, v, **kw):
        return k.shape != q.shape

    def gqa_kernel(*args, **kw):
        return "gqa"

    def make_entry(impl, sup):
        return SimpleNamespace(
            implementation=impl, supports=sup, dtypes=None, runtime_modes=None)

    stock_entries = {
        "nn.fused_attention": (
            make_entry(enc_kernel, enc_supports),
            make_entry(f32_kernel, f32_supports),
        ),
        "nn.fused_attention_gqa": (
            make_entry(gqa_kernel, gqa_supports),
        ),
    }

    def fake_stock_policy(q_shape, k_shape, v_shape, q_dtype, training, archs, *,
                          grouped=False, dev_id=None):
        assert dev_id == 3
        if grouped:
            pair = (gqa_kernel, gqa_supports)
            return ("nn.fused_attention_gqa", [(*pair, True)], [pair],
                    None, None, False, True)
        pairs = [(enc_kernel, enc_supports), (f32_kernel, f32_supports)]
        return ("nn.fused_attention", [(*p, True) for p in pairs], pairs,
                None, None, False, True)

    monkeypatch.setattr(attention, "_stock_fused_policy", fake_stock_policy)
    monkeypatch.setattr(
        attention._dispatch_module, "_candidates",
        lambda op, backend: stock_entries.get(op, ()))

    def invoke(dtype, shape=(1, 4, 128, 64), *, kv_shape=None, enable_gqa=False):
        q = make_tensor(dtype, shape)
        kv = make_tensor(dtype, shape if kv_shape is None else kv_shape)
        return attention._scaled_dot_product_attention_body(
            q, kv, kv, None, 0.0, False, None, enable_gqa, "top_left", "cuda")

    def key_for(dtype, shape=(1, 4, 128, 64), kv_shape=None):
        return (
            dtype, shape, shape if kv_shape is None else kv_shape,
            attention._dispatch_module.generation,
            attention._env_state["epoch"],
            (1, 2, 3),
        )

    # 1. Cross-thread overlapping FP16 dynamic flash miss + FP32 dtype rejection
    #    must not cache FP32's "dtype" miss onto the FP16 route key.
    ready, done = threading.Event(), threading.Event()
    fp16_flash_calls = [0]

    def fake_flash(q, *args, **kw):
        if q.dtype == "float32":
            attention._sdpa_flash_miss("dtype")
            return None
        fp16_flash_calls[0] += 1
        if fp16_flash_calls[0] == 1:
            attention._sdpa_flash_miss("returned_none")
            ready.set()
            assert done.wait(5)
            return None
        return "flash_hit"

    monkeypatch.setattr(attention, "_try_flash_scaled_dot_product_attention", fake_flash)
    monkeypatch.setattr(attention, "_native_scaled_dot_product_attention",
                        lambda *args, **kw: "native_out")

    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(invoke, "float16")
        assert ready.wait(5)
        assert invoke("float32") == "native_out"
        done.set()
        assert fut.result() == "native_out"
    assert key_for("float16") not in attention._ROUTES
    assert invoke("float16") == "flash_hit"
    assert fp16_flash_calls[0] == 2

    # 2. Same-thread nested cold walk, nested direct cache hit, AND nested
    #    explicit-policy (`_requested_attention`) walk inside
    #    `_try_flash_scaled_dot_product_attention` must not overwrite outer miss.
    attention._ROUTES.clear()
    fp16_nested_calls = [0]
    monkeypatch.setattr(attention, "_native_attention_dispatch",
                        lambda *args, **kw: "explicit_math")

    def fake_flash_nested(q, *args, **kw):
        if q.dtype == "float32":
            attention._sdpa_flash_miss("dtype")
            return None
        fp16_nested_calls[0] += 1
        if fp16_nested_calls[0] == 1:
            attention._sdpa_flash_miss("returned_none")
            # 2a. Nested default cold walk + warm direct hit
            assert invoke("float32", (1, 4, 128, 64)) == "native_out"
            assert invoke("float32", (1, 4, 128, 64)) == "encoder"
            # 2b. Nested explicit-policy (flash + math only) call
            policy_flags[:] = [True, False, True, False]
            try:
                assert invoke("float32", (1, 4, 64, 64)) == "explicit_math"
            finally:
                policy_flags[:] = [True, True, True, True]
            return None
        return "flash_hit"

    monkeypatch.setattr(attention, "_try_flash_scaled_dot_product_attention",
                        fake_flash_nested)
    assert invoke("float16") == "native_out"
    assert key_for("float16") not in attention._ROUTES
    assert attention._ROUTES[key_for("float32")][0] == "dtype"
    assert attention._ROUTES[key_for("float32")][2] is enc_kernel
    assert invoke("float16") == "flash_hit"
    assert fp16_nested_calls[0] == 2

    # 3. Overlapping native selections in BOTH LIFO and FIFO completion orders,
    #    plus an independent concurrent native writer, must bind every route to
    #    its own invocation-local kernel rather than shared native slots.
    def fake_flash_miss(q, *args, **kw):
        attention._sdpa_flash_miss("dtype")
        return None

    monkeypatch.setattr(attention, "_try_flash_scaled_dot_product_attention", fake_flash_miss)

    # 3a. LIFO completion order: enc starts, f32 starts and finishes, enc finishes.
    attention._ROUTES.clear()
    enc_ready, enc_done = threading.Event(), threading.Event()

    def fake_native_sync(q, k, *args, **kw):
        if k.shape != q.shape:
            attention._NATIVE_LAST_GROUPED[0] = gqa_kernel
            enc_ready.set()
            assert enc_done.wait(5)
            return "gqa"
        if q.shape == (1, 4, 128, 64):
            attention._NATIVE_LAST_FUSED[0] = enc_kernel
            enc_ready.set()
            assert enc_done.wait(5)
            return "encoder"
        attention._NATIVE_LAST_FUSED[0] = f32_kernel
        return "f32"

    monkeypatch.setattr(attention, "_native_scaled_dot_product_attention", fake_native_sync)

    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(invoke, "float32", (1, 4, 128, 64))
        assert enc_ready.wait(5)
        assert invoke("float32", (1, 4, 64, 64)) == "f32"
        enc_done.set()
        assert fut.result() == "encoder"
    assert attention._ROUTES[key_for("float32", (1, 4, 128, 64))][2] is enc_kernel
    assert attention._ROUTES[key_for("float32", (1, 4, 64, 64))][2] is f32_kernel
    assert invoke("float32", (1, 4, 128, 64)) == "encoder"
    assert invoke("float32", (1, 4, 64, 64)) == "f32"

    # 3b. FIFO (reverse) completion order: f32 starts first & pauses, enc starts
    #     & pauses, f32 overwrites shared slot & exits, enc resumes & commits.
    attention._ROUTES.clear()
    f32_started = threading.Event()
    enc_ready.clear()
    enc_done.clear()

    def flash_fifo(q, *args, **kw):
        attention._sdpa_flash_miss("dtype")
        if q.shape == (1, 4, 64, 64):
            f32_started.set()
            assert enc_ready.wait(5)
        return None

    def earlier_f32():
        try:
            return invoke("float32", (1, 4, 64, 64))
        finally:
            enc_done.set()

    monkeypatch.setattr(attention, "_try_flash_scaled_dot_product_attention", flash_fifo)
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(earlier_f32)
        assert f32_started.wait(5)
        assert invoke("float32", (1, 4, 128, 64)) == "encoder"
        assert fut.result() == "f32"
    assert attention._ROUTES[key_for("float32", (1, 4, 128, 64))][2] is enc_kernel
    assert attention._ROUTES[key_for("float32", (1, 4, 64, 64))][2] is f32_kernel
    assert invoke("float32", (1, 4, 128, 64)) == "encoder"
    assert invoke("float32", (1, 4, 64, 64)) == "f32"

    # 3c. Independent concurrent native writer clobbering shared slots (both
    #     non-grouped and grouped) must never poison Torch route admission.
    monkeypatch.setattr(attention, "_try_flash_scaled_dot_product_attention", fake_flash_miss)
    attention._ROUTES.clear()
    enc_ready.clear()
    enc_done.clear()
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(invoke, "float32", (1, 4, 128, 64))
        assert enc_ready.wait(5)
        attention._NATIVE_LAST_FUSED[0] = f32_kernel
        enc_done.set()
        assert fut.result() == "encoder"
    assert attention._ROUTES[key_for("float32", (1, 4, 128, 64))][2] is enc_kernel
    assert invoke("float32", (1, 4, 128, 64)) == "encoder"

    attention._ROUTES.clear()
    enc_ready.clear()
    enc_done.clear()
    with ThreadPoolExecutor(1) as pool:
        fut = pool.submit(invoke, "float32", (1, 4, 128, 64),
                          kv_shape=(1, 2, 128, 64), enable_gqa=True)
        assert enc_ready.wait(5)
        attention._NATIVE_LAST_GROUPED[0] = f32_kernel
        enc_done.set()
        assert fut.result() == "gqa"
    gqa_key = key_for("float32", (1, 4, 128, 64), (1, 2, 128, 64))
    assert attention._ROUTES[gqa_key][2] is gqa_kernel
    assert invoke("float32", (1, 4, 128, 64),
                  kv_shape=(1, 2, 128, 64), enable_gqa=True) == "gqa"

    # 4. Custom higher-priority predicates on both nn.fused_attention and
    #    nn.fused_attention_gqa must NEVER be invoked a second time by route
    #    classification on cold calls (even on finished tensors).
    for op, shape, kv_shape, gqa in (
        ("nn.fused_attention", (1, 4, 128, 64), (1, 4, 128, 64), False),
        ("nn.fused_attention_gqa", (1, 4, 128, 64), (1, 2, 128, 64), True),
    ):
        attention._ROUTES.clear()
        seen = []

        def custom_supports(*args, **kw):
            accepted = len(seen) >= 1
            seen.append(accepted)
            return accepted

        def custom_kernel(*args, **kw):
            return "custom"

        custom_entries = {
            **stock_entries,
            op: (make_entry(custom_kernel, custom_supports),) + stock_entries[op],
        }
        monkeypatch.setattr(
            attention._dispatch_module, "_candidates",
            lambda name, backend, ce=custom_entries: ce.get(name, ()))

        def native_with_custom(q, k, v, **kw):
            for e in custom_entries[op]:
                if e.supports(q, k, v, **kw):
                    return e.implementation(q, k, v, **kw)
            return "math"

        monkeypatch.setattr(attention, "_native_scaled_dot_product_attention",
                            native_with_custom)
        assert invoke("float32", shape, kv_shape=kv_shape, enable_gqa=gqa) in ("encoder", "gqa")
        assert seen == [False]
        assert attention._ROUTES[key_for("float32", shape, kv_shape)][2] is None
        assert invoke("float32", shape, kv_shape=kv_shape, enable_gqa=gqa) == "custom"
        assert seen == [False, True]

    # Restore stock entries for remaining checks.
    monkeypatch.setattr(
        attention._dispatch_module, "_candidates",
        lambda op, backend: stock_entries.get(op, ()))

    # 5. Mid-walk dispatch generation bump (e.g. concurrent override_kernel)
    #    refuses to commit a stale-generation route entry.
    attention._ROUTES.clear()
    orig_gen = attention._dispatch_module.generation
    try:
        stale_key = key_for("float32", (1, 4, 128, 64))

        def bumping_native(q, *args, **kw):
            attention._dispatch_module.generation += 1
            return "native_bumped"

        monkeypatch.setattr(attention, "_native_scaled_dot_product_attention",
                            bumping_native)
        assert invoke("float32", (1, 4, 128, 64)) == "native_bumped"
        assert stale_key not in attention._ROUTES
    finally:
        attention._dispatch_module.generation = orig_gen

    # 6. Runtime decline on replay demotes the cached direct kernel to None and
    #    falls back cleanly without resurrecting cleared entries.
    attention._ROUTES.clear()
    declining_calls = [0]

    def declining_kernel(*args, **kw):
        declining_calls[0] += 1
        return None

    dec_entry = make_entry(declining_kernel, enc_supports)
    monkeypatch.setattr(
        attention, "_stock_fused_policy",
        lambda *args, **kw: (
            "nn.fused_attention",
            [(declining_kernel, enc_supports, True)],
            [(declining_kernel, enc_supports)],
            None, None, False, True,
        ))
    monkeypatch.setattr(
        attention._dispatch_module, "_candidates",
        lambda op, backend: (dec_entry,) if op == "nn.fused_attention" else ())
    monkeypatch.setattr(attention, "_native_scaled_dot_product_attention",
                        lambda *args, **kw: "fallback_math")
    assert invoke("float32", (1, 4, 128, 64)) == "fallback_math"
    k_dec = key_for("float32", (1, 4, 128, 64))
    assert attention._ROUTES[k_dec][2] is declining_kernel
    assert invoke("float32", (1, 4, 128, 64)) == "fallback_math"
    assert declining_calls[0] == 1
    assert attention._ROUTES[k_dec][2] is None
    assert invoke("float32", (1, 4, 128, 64)) == "fallback_math"
    assert declining_calls[0] == 1

    # 7. Unsynced cold inputs with a `_POSSIBLE_REPEAT` producer (e.g. `clone`
    #    from `torch.tensor(...).to(dtype)`) must still admit `direct` so
    #    finished warm replays bypass native dispatch, while pending
    #    `_POSSIBLE_REPEAT` replays still fall back to native dispatch.
    attention._ROUTES.clear()
    monkeypatch.setattr(attention, "_stock_fused_policy", fake_stock_policy)
    monkeypatch.setattr(
        attention._dispatch_module, "_candidates",
        lambda op, backend: stock_entries.get(op, ()))
    native_calls = [0]

    def counting_native(*args, **kw):
        native_calls[0] += 1
        return "native_pending"

    monkeypatch.setattr(attention, "_peel_attention_qkv_views", lambda q, k, v, s: (q, k, v, s))
    monkeypatch.setattr(attention, "_native_scaled_dot_product_attention", counting_native)
    pending_q = make_tensor("float32", finished=False)
    assert attention._scaled_dot_product_attention_body(
        pending_q, pending_q, pending_q, None, 0.0, False, None, False,
        "top_left", "cuda") == "native_pending"
    assert native_calls[0] == 1
    assert attention._ROUTES[key_for("float32", (1, 4, 128, 64))][2] is enc_kernel
    # Pending `_POSSIBLE_REPEAT` replay still falls back to native SDPA.
    assert attention._scaled_dot_product_attention_body(
        pending_q, pending_q, pending_q, None, 0.0, False, None, False,
        "top_left", "cuda") == "native_pending"
    assert native_calls[0] == 2
    # Finished replay takes the cached direct kernel directly.
    assert invoke("float32", (1, 4, 128, 64)) == "encoder"
    assert native_calls[0] == 2


def test_sdpa_route_key_fast_hit_and_capture_isolation(monkeypatch):
    """R2-P1-1: _route_key() and fast lookup produce identical 21-tuples and isolate capture from eager routes."""
    import torch
    import jittor as jt
    from jittor.compat.torch.installers.nn import attention

    if not jt.has_cuda:
        pytest.skip("CUDA required")

    monkeypatch.setattr(attention, "_ROUTES", {})
    with jt.flag_scope(use_cuda=1):
        q = torch.randn((1, 4, 65, 32), dtype=torch.float16, device="cuda", requires_grad=True)
        k = torch.randn((1, 4, 128, 32), dtype=torch.float16, device="cuda", requires_grad=True)
        v = torch.randn((1, 4, 128, 32), dtype=torch.float16, device="cuda", requires_grad=True)
        jt.sync([q, k, v], True)

        # 1) Eager call populates _ROUTES with capturing=False
        out1 = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        out1.sync()
        assert len(attention._ROUTES) == 1
        eager_key = next(iter(attention._ROUTES.keys()))
        assert len(eager_key) == 21
        assert eager_key[16] is False  # _capturing position

        # 2) Second eager call hits the exact cached _ROUTES entry without calling _route_key()
        route_key_calls = [0]
        orig_rk = attention._route_key
        def spy_rk(*a, **kw):
            route_key_calls[0] += 1
            return orig_rk(*a, **kw)
        monkeypatch.setattr(attention, "_route_key", spy_rk)
        out2 = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        out2.sync()
        assert route_key_calls[0] == 0, "Fast lookup missed eager _ROUTES entry populated by _route_key()"
        assert len(attention._ROUTES) == 1

        # 3) Entering capture must miss eager_key, call _route_key(), and insert a separate capturing=True key
        monkeypatch.setattr(jt.core, "graph_capture_active", lambda: True)
        out3 = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        out3.sync()
        assert route_key_calls[0] >= 1, "Capture call reused eager _ROUTES entry instead of selecting independently"
        assert len(attention._ROUTES) == 2
        cap_keys = [k for k in attention._ROUTES.keys() if k != eager_key]
        assert len(cap_keys) == 1 and len(cap_keys[0]) == 21 and cap_keys[0][16] is True

        # 4) Second capture call hits the capture _ROUTES entry via fast lookup
        before_cap_hit = route_key_calls[0]
        out4 = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        out4.sync()
        assert route_key_calls[0] == before_cap_hit, "Fast lookup missed capture _ROUTES entry"

        # 5) Exiting capture hits the original eager_key again via fast lookup
        monkeypatch.setattr(jt.core, "graph_capture_active", lambda: False)
        out5 = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        out5.sync()
        assert route_key_calls[0] == before_cap_hit, "Fast lookup missed eager _ROUTES entry after exiting capture"
