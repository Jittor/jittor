"""Direct narrow border sampling must keep FP32 opmath and graph semantics."""
import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from _helpers.grid_sample_reference import bilinear_grid_sample
from jittor._runtime.dispatch import select_kernel
from jittor.backends.rocm.kernels.grid_sample import supports_border

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
@pytest.mark.parametrize('align', [False, True])
@pytest.mark.parametrize('hw', [(1, 7), (8, 1), (8, 7)])
def test_narrow_border_sampling(native_rocm, dtype, align, hw):
    rng = np.random.default_rng(71)
    with jt.no_grad():
        x = jt.array(rng.normal(size=(2, 5, *hw)).astype('float32')).cast(dtype).sync()
        g = jt.array(rng.uniform(-1.7, 1.7, size=(2, 133, 1, 2)).astype('float32')).cast(dtype).sync()
        assert supports_border(x, g, 'bilinear', 'border', align)
        assert select_kernel('nn.grid_sample', x, g, 'bilinear', 'border', align) is not None
        y = jt.nn.grid_sample(x, g, 'bilinear', 'border', align)
        assert y._producer_name() == 'code'
        y.sync()
        assert y.location() == 'device' and y.dtype == x.dtype
        ref = bilinear_grid_sample(x.float32().numpy(), g.float32().numpy(), 'border', align)
        rounded = jt.array(ref).cast(dtype).float32().numpy()
        np.testing.assert_allclose(y.float32().numpy(), rounded, rtol=.008, atol=.002)
    with jt.enable_grad():
        x.start_grad()
        assert not supports_border(x, g, 'bilinear', 'border', align)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16'])
def test_narrow_border_replay(native_rocm, dtype):
    rng = np.random.default_rng(72)
    with jt.runtime.scope(auto_graph_replay=0), jt.no_grad():
        x = jt.array(rng.normal(size=(2, 7, 9, 11)).astype('float32')).cast(dtype).sync()
        g = jt.array(rng.uniform(-1, 1, size=(2, 257, 1, 2)).astype('float32')).cast(dtype).sync()
        run = jt.capture_step(lambda a, b: jt.nn.grid_sample(a, b, 'bilinear', 'border', True), record=False)
        try:
            for _ in range(6):
                y = run(x, g).sync()
                ref = bilinear_grid_sample(x.float32().numpy(), g.float32().numpy(), 'border', True)
                rounded = jt.array(ref).cast(dtype).float32().numpy()
                np.testing.assert_allclose(y.float32().numpy(), rounded, rtol=.008, atol=.002)
                assert y.location() == 'device'
                g.assign(-g).sync()
            assert run.stats['replayed'] >= 2
        finally:
            run.invalidate()
