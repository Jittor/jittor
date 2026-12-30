"""Check cuDNN capture admission independently of the installed CUDA version."""

from types import SimpleNamespace

import pytest

import jittor as jt
from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as sdpa


@pytest.mark.parametrize("alignment,q_len,kv_len,width,sm80,masked,decline", [
    (1, 63, 125, 128, True, False, False),
    (128, 128, 256, 128, True, False, False),
    (128, 127, 256, 128, True, False, True),
    (128, 128, 257, 128, True, False, True),
    (128, 63, 125, 64, True, False, False),
    (128, 63, 125, 64, False, False, True),
    (128, 63, 125, 64, True, True, True),
])
def test_backward_capture_uses_the_actual_gradient_route(
        monkeypatch, alignment, q_len, kv_len, width, sm80, masked, decline):
    monkeypatch.setattr(sdpa, "_backward_capture_alignment", lambda lib: alignment)

    def sm80_available(device_id):
        assert device_id == 3
        return sm80

    monkeypatch.setattr(sdpa, "_fa2_sm80_available", sm80_available)
    q = SimpleNamespace(shape=(2, 4, q_len, width), dtype="bfloat16", device_id=3)
    kv = SimpleNamespace(shape=(2, 2, kv_len, width), dtype="bfloat16", device_id=3)
    bias = object() if masked else None
    with jt.flag_scope(keep_graph=0):
        assert not sdpa._unsafe_backward_capture(None, q, kv, kv, bias)
    with jt.flag_scope(keep_graph=2):
        assert sdpa._unsafe_backward_capture(None, q, kv, kv, bias) is decline
    monkeypatch.setattr(jt.core, "graph_capture_active", lambda: True)
    assert sdpa._unsafe_backward_capture(None, q, kv, kv, bias) is decline

@pytest.mark.parametrize("width,q_heads,kv_heads,gqa", [
    (32, 4, 4, False),
    (80, 4, 4, False),
    (32, 8, 2, True),
    (80, 8, 2, True),
])
def test_verified_entry_enforces_backward_capture_policy_for_warm_routes(
        monkeypatch, width, q_heads, kv_heads, gqa):
    """P1-1: _cudnn_fused_attention_verified must decline unsafe partial-tile captures just like the ordinary path."""
    monkeypatch.setattr(sdpa, "_library", lambda: object())
    monkeypatch.setattr(sdpa, "_backward_capture_alignment", lambda lib: 128)
    monkeypatch.setattr(sdpa, "_fa2_sm80_available", lambda dev: True)
    monkeypatch.setattr(sdpa, "_fa2_ampere_ada_available", lambda dev: False)
    monkeypatch.setattr(sdpa, "_supported", lambda *a, **kw: True)
    monkeypatch.setattr(sdpa, "_guard_training_determinism", lambda: None)

    q = jt.randn((1, q_heads, 65, width), dtype="float16").start_grad()
    k = jt.randn((1, kv_heads, 128, width), dtype="float16").start_grad()
    v = jt.randn((1, kv_heads, 128, width), dtype="float16").start_grad()

    with jt.flag_scope(keep_graph=2):
        assert sdpa._unsafe_backward_capture(object(), q, k, v, None) is True
        res = sdpa._cudnn_fused_attention_verified(
            q, k, v, is_causal=False, scale=None, enable_gqa=gqa,
            q_shape=tuple(q.shape), k_shape=tuple(k.shape),
            q_dt=q.dtype, pb=q.placement_backend, dev=q.device_id,
        )
        assert res is None
