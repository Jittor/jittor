"""Numerical coverage for the optional gfx928 FlashAttention training provider."""
import numpy as np
import pytest
import jittor as jt

from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import triton_causal, triton_flash_training as flash

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


def require_provider():
    if triton_causal._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('gfx928 required')
    if triton_causal._compiler_state() is None:
        pytest.skip('Vendor Triton-DAS compiler required')


def reference(q, k, v, dy, causal):
    group = q.shape[1] // k.shape[1]
    b, hk, n, d = k.shape
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)
    scale = np.float32(1 / np.sqrt(d))
    scores = (q @ k.swapaxes(-1, -2)) * scale
    if causal:
        scores = np.where(np.arange(q.shape[2])[:, None] >= np.arange(n)[None, :],
                          scores, -np.inf)
    p = np.exp(scores - scores.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    dp = dy @ v.swapaxes(-1, -2)
    ds = p * (dp - (p * dp).sum(-1, keepdims=True)) * scale
    dk = (ds.swapaxes(-1, -2) @ q).reshape(b, hk, group, n, d).sum(2)
    dv = (p.swapaxes(-1, -2) @ dy).reshape(b, hk, group, n, d).sum(2)
    return p @ v, ds @ k, dk, dv


def operands(dtype, m, n, d, group, layout, seed):
    rng = np.random.default_rng(seed)
    result = []
    for length, heads in ((m, 2 * group), (n, 2), (n, 2), (m, 2 * group)):
        if layout == 'token':
            with jt.no_grad():
                x = jt.array(rng.normal(size=(1, length, heads, d)).astype('float32')).cast(dtype).sync()
                x = x.permute(0, 2, 1, 3)
        elif layout == 'offset':
            # Offset the first element by one narrow scalar, and leave a
            # non-vector-aligned row pitch even though the last stride is 1.
            with jt.no_grad():
                base = jt.array(rng.normal(size=(1, heads, length, d + 1)).astype('float32')).cast(dtype).sync()
                x = base[:, :, :, 1:].sync()
        else:
            x = jt.array(rng.normal(size=(1, heads, length, d)).astype('float32')).cast(dtype)
        x.sync()
        x = x.detach()
        result.append(x.start_grad() if len(result) < 3 else x.stop_grad())
    return result


def evaluate(q, k, v, dy, causal):
    options = dict(is_causal=causal, enable_gqa=q.shape[1] != k.shape[1],
                   allow_reduced_precision=True)
    out = flash.training(q, k, v, **options)
    assert out is not None
    return [out, *jt.grad((out * dy).sum(), [q, k, v])]


def compare(outputs, ref, inputs, dtype):
    for output, expected in zip(outputs, ref):
        output.sync()
        assert output.location() == 'device'
        assert jt.core.dispatch_context([output])[0] == 'rocm'
        assert output.dtype == inputs[0].dtype
        np.testing.assert_allclose(output.float32().numpy(), expected,
                                   atol=.025 if dtype == 'bfloat16' else .004,
                                   rtol=.035 if dtype == 'bfloat16' else .008)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('causal', [False, True])
@pytest.mark.parametrize('m,n,d,group,layout', [
    (197, 197, 64, 1, 'offset'),
    (257, 129, 128, 3, 'token'),
    (513, 513, 128, 2, 'offset'),
    (1024, 1024, 64, 4, 'dense'),
    (2048, 2048, 128, 1, 'token'),
    (129, 257, 128, 2, 'token'),
])
def test_training_tiles(dtype, causal, m, n, d, group, layout):
    require_provider()
    with jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1, backend_fallback='error'):
        args = operands(dtype, m, n, d, group, layout, 928)
        if layout == 'offset':
            assert args[0]._storage_strides()[-2] == d + 1
            assert args[0]._storage_offset() % 8 != 0
        with jt.no_grad():
            ref = reference(*(x.float32().numpy() for x in args), causal)
        compare(evaluate(*args, causal), ref, args, dtype)


def test_training_graph_replay():
    require_provider()
    with jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1, backend_fallback='error'):
        def step(q, k, v, dy):
            return evaluate(q, k, v, dy, True)

        capture = jt.capture_step(step, record=True)
        try:
            for seed in range(5):
                args = operands('bfloat16', 257, 257, 128, 2, 'token', seed)
                with jt.no_grad():
                    ref = reference(*(x.float32().numpy() for x in args), True)
                compare(capture(*args), ref, args, 'bfloat16')
            assert capture.refused is None
            assert capture.stats['graph'] > 0, capture._graph_refused
        finally:
            capture.invalidate()
