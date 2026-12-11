"""Real-device coverage for the precompiled ROCm decode launchers."""
import math

import jittor as jt
import numpy as np
import pytest

from _helpers.rocm import native_rocm  # noqa: F401

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='requires ROCm')


@pytest.fixture
def launchers():
    from jittor.backends.rocm.decode_fast import load

    return load()


def _array(x, dtype):
    return jt.array(x).cast(dtype).stop_grad()


def _device(x):
    assert x.is_finished
    assert x.location() == 'device'
    assert jt.core.dispatch_context([x])[0] == 'rocm'


@pytest.mark.parametrize('dtype,width,length,heads,kv_heads,mask_kind,scale,causal,strided', [
    ('float32', 32, 1, 2, 2, None, None, False, False),
    ('float16', 64, 79, 8, 2, 'bool', None, False, False),
    ('bfloat16', 80, 255, 6, 1, 'float32', .35, False, True),
    ('float32', 128, 257, 8, 4, None, -1.7, False, False),
    ('bfloat16', 256, 4097, 4, 2, None, None, False, False),
    ('float16', 33, 129, 4, 4, 'float16', None, False, True),
    ('float32', 96, 259, 4, 1, None, None, True, True),
    ('float32', 19, 323, 4, 4, None, 0., False, True),
])
def test_direct_sdpa(launchers, dtype, width, length, heads, kv_heads, mask_kind, scale, causal, strided):
    rng = np.random.default_rng(913)
    batch, value_width = 2, width - 1 if strided else width
    with jt.no_grad():
        q = _array(rng.normal(size=(batch, heads, 1, width)).astype('float32'), dtype)
        if strided:
            k = _array(rng.normal(size=(batch, length, kv_heads, width)).astype('float32'), dtype).transpose(1, 2)
            v = _array(rng.normal(size=(batch, length, kv_heads, 2*value_width)).astype('float32'), dtype)
            v = v[..., 1::2].transpose(1, 2)
        else:
            k = _array(rng.normal(size=(batch, kv_heads, length, width)).astype('float32'), dtype)
            v = _array(rng.normal(size=(batch, kv_heads, length, value_width)).astype('float32'), dtype)
        mask = None
        if mask_kind == 'bool':
            raw = rng.random((batch, 1, 1, length)) > .3
            raw[0] = False
            mask = _array(raw, 'bool')
        elif mask_kind is not None:
            raw = rng.normal(size=(heads, 1, length)).astype('float32')
            raw[0] = -np.inf
            mask = _array(raw, mask_kind)
        jt.sync([q, k, v] + ([mask] if mask is not None else []), False)
        out = launchers.sdpa_decode(q, k, v, mask, causal, scale, heads != kv_heads)
        assert out is not None
        assert out.placement_backend == q.placement_backend
        _device(out)
        assert out.is_stop_grad() and out.dtype == q.dtype
        a, b, c = [x.float32().numpy().astype(np.float64) for x in (q, k, v)]
        b, c = [x.repeat(heads // kv_heads, axis=1) for x in (b, c)]
        scores = (a @ b.swapaxes(-2, -1)) * (1 / math.sqrt(width) if scale is None else scale)
        if mask is not None:
            m = mask.float32().numpy()
            scores += np.where(m, 0., -np.inf) if mask_kind == 'bool' else m
        elif causal:
            scores[..., 1:] = -np.inf
        top = scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores - np.where(np.isinf(top), 0., top))
        total = weights.sum(axis=-1, keepdims=True)
        expected = (weights / np.where(total > 0, total, 1.)) @ c
        tolerance = {'float32': 2e-5, 'float16': 7e-4, 'bfloat16': 5e-3}[dtype]
        np.testing.assert_allclose(out.float32().numpy(), expected, rtol=tolerance, atol=tolerance / 8)


@pytest.mark.parametrize('dtype,dim,strided', [
    ('float32', 0, False), ('float16', 1, True), ('bfloat16', 2, False),
    ('int32', -2, True), ('int64', -1, True), ('bfloat16', -1, False),
])
def test_direct_cat2(launchers, dtype, dim, strided):
    axis = dim % 4
    shape = [2, 3, 4, 16 if not strided and dim != -1 else 13]
    other = shape.copy()
    other[axis] += 1
    with jt.no_grad():
        a, b = [_array(np.arange(np.prod(s)).reshape(s), dtype) for s in (shape, other)]
        if strided:
            a, b = a[..., 1::2], b[..., 1::2]
        jt.sync([a, b], False)
        out = launchers.cat2([a, b], dim)
        assert out is not None
        assert out.placement_backend == a.placement_backend
        _device(out)
        assert out.dtype == a.dtype
        if dtype in ('float16', 'bfloat16'):
            a, b, out = [x.float32() for x in (a, b, out)]
        np.testing.assert_array_equal(out.numpy(), np.concatenate([a.numpy(), b.numpy()], axis=dim))


def test_direct_declines_pending_grad_and_capture(launchers):
    q = jt.ones((1, 4, 1, 32))
    k = jt.ones((1, 4, 19, 32))
    jt.sync([q, k], True)
    assert launchers.sdpa_decode(q, k, k, None, False, None, False) is None
    assert launchers.cat2([q, q], -2) is None
    joined = jt.concat([q, q], -2)
    np.testing.assert_array_equal(jt.grad(joined.sum(), q).numpy(), np.full(q.shape, 2.))
    with jt.no_grad():
        pending = q + 1
        assert launchers.sdpa_decode(pending, k, k, None, False, None, False) is None
        assert not pending.is_finished
        assert launchers.cat2([pending, q], -2) is None
        assert not pending.is_finished
        q.stop_grad()
        k.stop_grad()
        with jt.flag_scope(keep_graph=2):
            assert launchers.sdpa_decode(q, k, k, None, False, None, False) is None
            assert launchers.cat2([q, q], -2) is None
        jt.core._state_capture_begin()
        try:
            assert launchers.sdpa_decode(q, k, k, None, False, None, False) is None
            assert launchers.cat2([q, q], -2) is None
        finally:
            jt.core._state_capture_end()


def test_repeated_kv(launchers):
    with jt.no_grad():
        q, k, v = [jt.rand(shape).stop_grad() for shape in
                   ((1, 6, 1, 33), (1, 2, 19, 33), (1, 2, 19, 33))]
        jt.sync([q, k, v], False)
        repeated = [x.unsqueeze(2).broadcast((1, 2, 3, 19, 33)).reshape((1, 6, 19, 33))
                    for x in (k, v)]
        assert not any(x.is_finished for x in repeated)
        expected = launchers.sdpa_decode(q, k, v, None, False, None, True)
        out = launchers.sdpa_decode(q, *repeated, None, False, None, False)
        assert out is not None
        assert not any(x.is_finished for x in repeated)
        _device(out)
        np.testing.assert_array_equal(out.numpy(), expected.numpy())


def test_torch_decode_module_and_rotary_dispatch():
    # Install the Torch frontend in a child, not in the native test session.
    from _helpers.child_process import run_child_script

    result = run_child_script(r'''
import jittor as jt
import numpy as np
import torch
from unittest.mock import patch
from jittor._runtime import forbid_backend_fallbacks
from jittor.backends.rocm.decode_fast import load
from jittor._runtime.dispatch import override_kernel

class RoundBeforeWeightRMSNorm(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(weight)
        self.variance_epsilon = 1e-5

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        return self.weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True)
                                              + self.variance_epsilon)).to(dtype)

class Nested(torch.nn.Module):
    def __init__(self, child):
        super().__init__()
        self.child = child

    def forward(self, x):
        return self.child(x)

def read(x):
    x.sync()
    assert x.location() == 'device'
    return x.float().cpu().numpy()

with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
    launchers = load()
    x = torch.full((2, 5), .25, device='cuda', dtype=torch.bfloat16)
    rms = RoundBeforeWeightRMSNorm(torch.full((5,), .47, device='cuda', dtype=x.dtype))
    linear = torch.nn.Linear(5, 7, device='cuda', dtype=x.dtype).eval()
    fst = torch.nn.functional
    jt.sync([x, rms.weight, linear.weight, linear.bias], True)
    rms_model, linear_model = Nested(rms), Nested(linear)
    expected = read(rms.forward(x))
    read(rms_model(x))
    result = rms_model(x)
    assert result.is_finished, 'expected a direct RMSNorm launch for materialized inputs'
    np.testing.assert_array_equal(read(result), expected)
    expected = read(fst.linear(x, linear.weight, linear.bias))
    for _ in range(2):
        np.testing.assert_array_equal(read(linear_model(x)), expected)
    with patch.object(fst, 'linear', lambda x, w, b: x * 4):
        np.testing.assert_array_equal(read(linear_model(x)), np.ones((2, 5)))
    with override_kernel('nn.rms_norm.inference', 'rocm', lambda x, *_: torch.zeros_like(x)):
        np.testing.assert_array_equal(read(rms_model(x)), np.zeros((2, 5)))
    np.testing.assert_array_equal(read(rms_model(x)), read(rms.forward(x)))
    rms.forward = lambda x: x * 8
    np.testing.assert_array_equal(read(rms_model(x)), np.full((2, 5), 2.))

    # A pending rotate-half and the associated fused NeoX recognition must
    # retain the same inputs, output bits, and autograd behavior.
    data = np.arange(48, dtype=np.float32).reshape(1, 2, 3, 8)
    x = torch.tensor(data, device='cuda')
    cosine, sine = torch.full_like(x, .5), torch.full_like(x, .25)
    rotated = torch.cat((-x[..., 4:], x[..., :4]), dim=-1)
    y = x * cosine + rotated * sine
    expected = data * .5 + np.concatenate((-data[..., 4:], data[..., :4]), axis=-1) * .25
    np.testing.assert_array_equal(read(y), expected)
    # The native arithmetic path must relinquish selection to a live override.
    hits = []
    def replacement(x, c, s):
        hits.append(True)
        return x * 3
    with override_kernel('nn.neox_rope.inference', 'rocm', replacement):
        y = x * cosine + torch.cat((-x[..., 4:], x[..., :4]), dim=-1) * sine
        np.testing.assert_array_equal(read(y), data * 3)
    assert hits == [True]

    # Pending dense GQA: compare the native graph constructor with the stock
    # single-query provider across a change of length, without forcing inputs.
    from jittor.backends.rocm import decode_fast
    from jittor.backends.rocm.kernels import single_query_attention
    for length in (131, 257, 513, 131):
        q = torch.ones((1, 4, 1, 24), device='cuda') * .5
        k = torch.ones((1, 2, length, 24), device='cuda') * .25
        v = torch.ones_like(k) * .75
        assert not q.is_finished
        assert decode_fast._pending_stock()
        direct = launchers.pending_sdpa(q, k, v, None, True,
                                       decode_fast._SOURCE, decode_fast._PENDING_TYPES)
        assert direct is not None and not direct.is_finished
        expected = single_query_attention.pending_decode(q, k, v, scale=None, enable_gqa=True)
        np.testing.assert_array_equal(read(direct), read(expected))
        with patch.object(type(q), '_storage_strides', lambda self: (0, 0, 0, 1)):
            assert launchers.pending_sdpa(q, k, v, None, True,
                                         decode_fast._SOURCE, decode_fast._PENDING_TYPES) is None

    q = torch.ones((1, 4, 1, 16), device='cuda')
    k = torch.ones((1, 2, 33, 16), device='cuda')
    jt.sync([q, k], True)
    direct = launchers.sdpa_decode(q, k, k, None, False, None, True)
    assert direct is not None and direct.is_finished
    observed = fst.scaled_dot_product_attention(q, k, k, enable_gqa=True)
    assert observed.is_finished
    np.testing.assert_array_equal(read(observed), read(direct))
    with override_kernel('nn.fused_attention_gqa', 'rocm', lambda q, k, v, **kw: q * 5):
        np.testing.assert_array_equal(read(fst.scaled_dot_product_attention(q, k, k, enable_gqa=True)),
                                      np.full(q.shape, 5.))

    # Mixed native jt.Var + torch.Tensor operands or mismatched frontend scope must decline.
    v_native = jt.ones((1, 4, 1, 16)).stop_grad()
    k_native = jt.ones((1, 2, 33, 16)).stop_grad()
    jt.sync([v_native, k_native], True)
    assert launchers.cat2([v_native, q], -1) is None
    assert launchers.cat2([q, v_native], -1) is None
    assert launchers.sdpa_decode(v_native, k, k, None, False, None, True) is None
    assert launchers.sdpa_decode(q, k_native, k, None, False, None, True) is None
    token = jt.core._set_tensor_frontend_type(jt.Var)
    try:
        assert launchers.cat2([q, q], -1) is None
        assert launchers.sdpa_decode(q, k, k, None, False, None, True) is None
    finally:
        jt.core._reset_tensor_frontend_type(token)
    joined_mixed = torch.cat([v_native, q], dim=-1)
    assert type(joined_mixed) is torch.Tensor
    np.testing.assert_array_equal(read(joined_mixed), np.ones((1, 4, 1, 32)))
''', env={'JITTOR_TORCH_SHIM': '1', 'REAL_TORCH_SITE': ''}, text=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout
