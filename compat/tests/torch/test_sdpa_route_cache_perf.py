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
        with sdpa_kernel([]), pytest.raises(RuntimeError, match="No available kernel"):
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
        with sdpa_kernel([]), pytest.raises(RuntimeError, match="No available kernel"):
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
