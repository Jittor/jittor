"""ROCm materialized transposes and fusible inference activations."""

import numpy as np
import pytest
import jittor as jt

from _helpers.rocm import native_rocm

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('shape,axes', [
    ((3, 65, 67, 16), (0, 2, 1, 3)),                  # partial vector tiles
    ((2, 7, 11, 73, 12), (0, 3, 1, 2, 4)),            # swapped group of axes
    ((2, 65, 137, 2, 4), (0, 2, 1, 3, 4)),            # merged suffix
    ((3, 271, 175), (0, 2, 1)),                        # scalar transpose
    ((3, 520, 1032), (0, 2, 1)),                       # aligned vector transpose
    ((3, 65, 67, 17), (0, 2, 1, 3)),                   # unaligned suffix
])
def test_transpose_materializes_bits(dtype, shape, axes):
    raw = ((np.arange(np.prod(shape)) % 127 - 63) / 8).astype(np.float32).reshape(shape)
    raw.flat[:4] = [0., -0., np.inf, np.nan]
    with jt.no_grad():
        x = jt.array(raw).cast(dtype).sync()
        y = x._storage_permute(axes).contiguous().sync()
        assert y.location() == 'device' and y._storage_is_contiguous()
        expected = x.float32().numpy().transpose(axes)
        np.testing.assert_array_equal(y.float32().numpy().view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize('layout', ['offset', 'broadcast'])
def test_packed_transpose_strided_fallback(layout):
    shape = (2, 47, 95, 16)
    raw = (np.arange(np.prod(shape) + 1) % 511).astype(np.float32)
    with jt.no_grad():
        x = jt.array(raw)[1:].reshape(shape) if layout == 'offset' else jt.array(raw[1:]).reshape(shape)
        expected = raw[1:].reshape(shape)
        if layout == 'broadcast':
            x = x[:1].broadcast(shape)
            assert x._storage_strides()[0] == 0
            expected = np.broadcast_to(expected[:1], shape)
        else:
            assert x._storage_offset() == 1
        y = x._storage_permute((0, 2, 1, 3)).contiguous().sync()
        assert y.location() == 'device'
        np.testing.assert_array_equal(y.numpy(), expected.transpose(0, 2, 1, 3))


def test_packed_transpose_gradient():
    shape = (43, 107, 32)
    weights = (np.arange(np.prod(shape)) % 127).astype(np.float32).reshape(107, 43, 32)
    x = jt.ones(shape).start_grad()
    y = x._storage_permute((1, 0, 2)).contiguous().sync()
    dx = jt.grad((y * jt.array(weights)).sum(), x).sync()
    assert dx.location() == 'device'
    np.testing.assert_array_equal(dx.numpy(), weights.transpose(1, 0, 2))


@pytest.mark.parametrize('kind', ['silu', 'hardswish', 'hardsigmoid'])
@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_activation_kept_graph_preserves_opmath(kind, dtype):
    from jittor.backends.rocm.kernels import hard_activation as provider

    raw = np.linspace(-20, 20, 257, dtype=np.float32)
    raw[:8] = [-np.inf, np.inf, np.nan, -0., 0., 65504., -65504., -3.]
    with jt.no_grad():
        x = jt.array(raw).cast(dtype).sync()
        eager = provider.hard_activation(x, kind)
        assert eager._producer_op() == 'code'
        expected = eager.float32().numpy()
        with jt.flag_scope(keep_graph=1):
            pending = getattr(jt.nn, kind)(x)
            assert pending._producer_op() != 'code'
            result = (pending.float32() * 2.).sync()
            assert pending.dtype == x.dtype and not pending.requires_grad
            assert result.location() == 'device'
            got = result.numpy()
        np.testing.assert_allclose(got, expected * 2, rtol=2e-6, atol=0.)
        np.testing.assert_array_equal(np.signbit(got[expected == 0]),
                                      np.signbit(expected[expected == 0]))


def test_transpose_and_strided_silu_graph_read_live_inputs():
    shape = (2, 65, 69, 16)
    axes = (0, 2, 1, 3)
    raw = ((np.arange(np.prod(shape)) % 127 - 63) / 32).astype(np.float32).reshape(shape)

    def forward(x):
        view = x._storage_permute(axes)
        # Return a materialization as well as the activation of a strided
        # input, so replay exercises both routes on changing input values.
        return view.contiguous(), (jt.nn.silu(view) * 1.5 + 2.)

    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        step = jt.capture_step(forward, record=True)
        try:
            for i in range(7):
                data = raw + np.float32(i / 4)
                materialized, activated = step(jt.array(data).sync())
                assert materialized.sync().location() == activated.sync().location() == 'device'
                expected = data.transpose(axes)
                np.testing.assert_array_equal(materialized.numpy(), expected)
                np.testing.assert_allclose(activated.numpy(), expected / (1. + np.exp(-expected)) * 1.5 + 2.,
                                           rtol=2e-6, atol=1e-7)
            assert step.refused is None and step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()
