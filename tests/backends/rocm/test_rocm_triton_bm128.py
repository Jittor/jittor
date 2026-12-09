"""Real-device coverage for gfx928 aligned wide inference tiles."""
import math
import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from jittor.backends.rocm.kernels import triton_causal as attention
from jittor._runtime.backend_libraries import get_library_ops

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('dtype,length,key_length,packed', [
    ('bfloat16', 1088, 1088, True),
    ('float16', 1024, 1024, False),
    ('bfloat16', 1152, 256, True),
])
def test_wide_attention(dtype, length, key_length, packed):
    if attention._device_arch(jt.current_device()) != 'gfx928' or attention._compiler_state() is None:
        pytest.skip('gfx928 vendor Triton required')
    rng = np.random.default_rng(17)
    b, h, d = 1, 3, 128
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, transpose_storage_view=1):
        def make(l):
            shape = (b, l, h, d) if packed else (b, h, l, d)
            # Offset dense input exercises actual live-pointer alignment.
            if packed:
                return jt.array(rng.normal(size=shape).astype('float32')).cast(dtype).permute(0, 2, 1, 3)
            return jt.array(rng.normal(size=math.prod(shape)+1).astype('float32')).cast(dtype)[1:].reshape(shape)
        q, k, v = make(length), make(key_length), make(key_length)
        path, name, bm, warps, shared = attention._artifact(
            d, dtype, 64, False, length, True, 0, 1,
            attention._cache_root(jt.flags.cache_path), token_heads=h if packed else 0,
            token_output=packed, key_length=key_length if key_length != length else 0,
            aligned_buffers=True, wide_tile=True)
        assert (bm, warps) == (128, 8)
        def compute(q, k, v):
            y = get_library_ops('hipblas').hipblas_triton_causal(
                q, k, v, path, name, length, h, 1, bm, warps, shared,
                False, False, packed, packed, key_length if key_length != length else 0, True)
            return y.permute(0, 2, 1, 3) if packed else y
        y = compute(q, k, v)
        y.sync()
        assert y.location() == 'device' and jt.core.dispatch_context([y])[0] == 'rocm'
        rows = [0, 63, 127, 128, length-1]
        a, c, e = (x.float32().numpy() for x in (q, k, v))
        score = a[:, :, rows].astype('float64') @ c.astype('float64').swapaxes(-1, -2) / math.sqrt(d)
        prob = np.exp(score - score.max(-1, keepdims=True))
        prob /= prob.sum(-1, keepdims=True)
        np.testing.assert_allclose(y.float32().numpy()[:, :, rows], prob @ e, rtol=.025, atol=.008)
        if packed:
            # Replay the same loaded artifact with new values, not just the
            # output from the warmup. Constant V makes an exact oracle.
            # The capture boundary snapshots dense inputs. Construct the
            # packed views inside the step, just as projection consumers do.
            def compute_packed(q_rows, k_rows, v_rows):
                return compute(*(x.permute(0, 2, 1, 3) for x in (q_rows, k_rows, v_rows)))
            q_rows, k_rows = (x.permute(0, 2, 1, 3).contiguous() for x in (q, k))
            step = jt.capture_step(compute_packed, record=True)
            try:
                for i in range(5):
                    values = jt.full((b, key_length, h, d), i, dtype=dtype)
                    result = step(q_rows, k_rows, values)
                    result.sync()
                    np.testing.assert_allclose(result.float32().numpy(), i, rtol=.01, atol=.008)
                assert step.stats['graph'] > 0, step._graph_refused
            finally:
                step.invalidate()


def test_large_bf16_biased_gemm_reuses_plan_with_live_bias():
    if attention._device_arch(jt.current_device()) != 'gfx928':
        pytest.skip('gfx928 required')
    # Exceeds the previous tuning work ceiling while keeping the oracle
    # small: every product is the same exactly representable FP32 sum.
    rows, cols, inner = 1536, 1536, 1024
    with jt.no_grad(), jt.flag_scope(amp_reg=0, auto_graph_replay=0):
        op = get_library_ops('hipblas').hipblas_linear_bias
        x = jt.full((rows, inner), 1/32, dtype='bfloat16')
        w = jt.full((cols, inner), 1/32, dtype='bfloat16')
        for i in range(3):
            bias = jt.full((cols,), i/4, dtype='bfloat16')
            y = op(x, w, bias)
            y.sync()
            assert y.location() == 'device' and jt.core.dispatch_context([y])[0] == 'rocm'
            np.testing.assert_array_equal(y.float32().numpy(), 1+i/4)
