"""CUDA numerical and host dispatch contracts for float32 fused attention."""

from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
from _helpers import capability


@pytest.fixture
def fa():
    if not capability.check_accelerator("cuda", backend=jt).enabled:
        pytest.skip("requires CUDA")
    from jittor.backends.cuda.kernels.nn import fused_attention_f32_cuda
    with jt.flag_scope(use_cuda=1, backend_fallback="error", transpose_storage_view=1):
        yield fused_attention_f32_cuda


def _device(x):
    x.sync()
    assert x.location() == "device" and x.device_id >= 0
    return x.numpy()


def _packed(data):
    p = jt.array(data).start_grad()
    p.sync()
    return p, [p[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]


def _reference(q, k, v, dy, *, causal=False, mask=None, multiplier=1):
    q, k, v, dy = [x.astype(np.float64) for x in (q, k, v, dy)]
    group = q.shape[1] // k.shape[1]
    k, v = k.repeat(group, 1), v.repeat(group, 1)
    scale = q.shape[-1] ** -0.5
    scores = q @ k.swapaxes(-1, -2) * scale
    if causal:
        scores = np.where(np.triu(np.ones(scores.shape[-2:], bool), 1), -np.inf, scores)
    if mask is not None:
        scores = np.where(mask, scores, -np.inf) if mask.dtype == bool else scores + mask
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    dp = (dy @ v.swapaxes(-1, -2)) * multiplier
    ds = p * (dp - (p * dp).sum(-1, keepdims=True)) * scale

    def reduce_heads(x):
        b, h, s, d = x.shape
        return x.reshape(b, h // group, group, s, d).sum(2)

    return ((p * multiplier) @ v, ds @ k, reduce_heads(ds.swapaxes(-1, -2) @ q),
            reduce_heads((p * multiplier).swapaxes(-1, -2) @ dy))


@pytest.mark.parametrize("dropout", [0., 0.25])
def test_packed_training_cache_and_dropout(fa, dropout):
    rng = np.random.default_rng(123)
    data = rng.normal(size=(1, 32, 3, 2, 32)).astype("f")
    # Identity values expose which probabilities survived dropout. Check the
    # entire backward against those same decisions without duplicating the RNG.
    if dropout:
        data[:, :, 2] = np.eye(32)[:, None, :]
    q, k, v = data.transpose(2, 0, 3, 1, 4)
    dy = rng.normal(size=q.shape).astype("f")
    previous = None
    for _ in range(3):
        p, views = _packed(data)
        assert fa._packed_qkv_root_for_training(*views) is not None
        before = jt.core._code_source_cache_stats()
        out = fa._fused_attention_f32(*views, is_causal=True, dropout_p=dropout)
        grad = jt.grad((out * jt.array(dy)).sum(), p)
        after = jt.core._code_source_cache_stats()
        y = _device(out)
        dq, dk, dv = _device(grad).transpose(2, 0, 3, 1, 4)
        multiplier = (y != 0) / (1 - dropout) if dropout else 1
        expected = _reference(q, k, v, dy, causal=True, multiplier=multiplier)
        for actual, ref in zip((y, dq, dk, dv), expected):
            np.testing.assert_allclose(actual, ref, atol=5e-6, rtol=1e-4)
        if previous is not None:
            assert after[0] >= before[0] + 3 and after[1] == before[1]
            if dropout:
                assert not np.array_equal(previous, y)
        previous = y


@pytest.mark.parametrize("seq,group,kind", [(False, 1, "bool"), (True, 1, "float"),
                                            (True, 2, "bool"), (False, 2, "float")])
def test_unpacked_kept_graph(fa, seq, group, kind):
    rng = np.random.default_rng(53)
    q, k, v, dy = [rng.normal(size=(1, h, s, 32)).astype("f")
                   for h, s in [(4, 13), (4 // group, 17), (4 // group, 17), (4, 13)]]
    mask = rng.normal(size=(13, 17)).astype("f")
    if kind == "bool":
        mask = mask > -1
    expected = _reference(q, k, v, dy, mask=mask)

    def var(a):
        if seq:
            t = jt.array(a.swapaxes(1, 2).copy()).start_grad()
            return t.transpose(0, 2, 1, 3)
        return jt.array(a).start_grad()

    with jt.flag_scope(keep_graph=2):
        inputs = [var(a) for a in (q, k, v)]
        out = fa._fused_attention_f32(*inputs, attn_mask=jt.array(mask).stop_grad(),
                                      enable_gqa=group > 1)
        grads = jt.grad((out * jt.array(dy)).sum(), inputs)
        for x, ref in zip([out, *grads], expected):
            np.testing.assert_allclose(_device(x), ref, atol=5e-6, rtol=1e-4)


def test_transposed_grad_out(fa):
    rng = np.random.default_rng(14)
    q, k, v, dy = [rng.normal(size=(1, 2, 11, 32)).astype("f") for _ in range(4)]
    op = fa._FusedAttentionF32()
    call = fa._Call(32 ** -0.5, False, fa._NO_MASK, (False,) * 3, 0.)
    out = op.execute(jt.array(q), jt.array(k), jt.array(v), call)
    dout = jt.array(dy.swapaxes(1, 2).copy())._storage_permute((0, 2, 1, 3))
    assert not dout._storage_is_contiguous()
    grads = op.grad(dout)[:3]
    for x, ref in zip([out, *grads], _reference(q, k, v, dy)):
        np.testing.assert_allclose(_device(x), ref, atol=5e-6, rtol=1e-4)


def test_factorized_view_inference(fa):
    rng = np.random.default_rng(77)
    data = rng.normal(size=(1, 72, 3, 2, 32)).astype("f")
    q, k, v = data.transpose(2, 0, 3, 1, 4)
    a, b = [rng.normal(size=(1, 2, 72, n)).astype("f") for n in (8, 9)]
    bias = (a[..., None] + b[..., None, :]).reshape(1, 2, 72, 72)
    expected = _reference(q, k, v, q, mask=bias)[0]
    with jt.no_grad(), patch.object(fa, "_mask_layout", side_effect=AssertionError):
        for _ in range(2):
            p = jt.array(data)
            p.sync()
            views = [p[:, :, i].transpose(0, 2, 1, 3) for i in range(3)]
            mask = (jt.array(a)[..., None] + jt.array(b)[..., None, :]).reshape(bias.shape)
            info = fa._view_source.cache_info()
            y = fa._fused_attention_f32(*views, attn_mask=mask)
            np.testing.assert_allclose(_device(y), expected, atol=5e-6, rtol=1e-4)
        assert fa._view_source.cache_info().hits == info.hits + 1


def test_gradient_observers_decline_packing(fa):
    for name in ("retains_grad", "_retains_grad", "_backward_hooks", "register_hook"):
        p, views = _packed(np.ones((1, 8, 3, 2, 32), "f"))
        assert fa._packed_qkv_root_for_training(*views) is not None
        if name == "register_hook":
            seen = []
            views[2].register_hook(lambda g: seen.append(g))
        else:
            setattr(views[2], name, True)
        assert fa._packed_qkv_root_for_training(*views) is None
        if name == "register_hook":
            out = fa._fused_attention_f32(*views)
            jt.grad(out.sum(), p).sync()
            assert len(seen) == 1


@pytest.mark.parametrize("flag", ["tracing", "active"])
def test_capture_unwrap_respects_observers(fa, flag):
    with jt.flag_scope(keep_graph=2):
        p, views = _packed(np.ones((1, 16, 3, 2, 32), "f"))
        pending = [v.contiguous() for v in views]
        assert all(t._is_pending_contiguous() for t in pending)
        assert fa._packed_qkv_root_for_training(*pending) is None
        with patch.object(fa.step_capture, flag, return_value=True):
            root = fa._packed_qkv_root_for_training(*pending)
            assert root is not None and tuple(root.shape) == tuple(p.shape)
            pending[1]._retains_grad = True
            assert fa._packed_qkv_root_for_training(*pending) is None


def test_launch_specialization_and_bounds(fa):
    def sources(d=32, seq=(False,) * 3, mask=fa._NO_MASK, scale=.1, group=1,
                causal=False, packed=False, dout=None, delta="float", strided=False):
        call = fa._Call(scale, causal, mask, seq, 0., group, packed)
        return (fa._row_delta_fused_launch(d, call, dout),
                fa._backward_launch(d, call, delta, dout, strided))

    row, bwd = sources()
    for kwargs in (dict(d=64), dict(seq=(True, False, True)), dict(group=2),
                   dict(causal=True), dict(packed=True), dict(dout=True),
                   dict(mask=(1, None, (0, 0, 0, 1))), dict(scale=.2)):
        other_row, other_bwd = sources(**kwargs)
        assert other_row != row and other_bwd != bwd
    assert sources(strided=True)[1] != bwd and sources(delta="double")[1] != bwd
    assert sources(dout=False)[0] is row and sources()[1] is bwd
    assert sources(mask=(2, None, (0, 0, 1, 0))) != sources(mask=(2, None, (0, 0, 0, 1)))
    for i in range(257):
        sources(scale=1. / (i + 1))
    for cache in (fa._backward_source, fa._row_delta_fused_source):
        assert cache.cache_info().currsize == cache.cache_info().maxsize == 256
    for cache in (fa._forward_source, fa._short_forward_source, fa._view_source):
        assert cache.cache_info().maxsize == 256
