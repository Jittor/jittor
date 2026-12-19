"""Exercise the native ROCm BackendOpSlot implementations on a real device."""
import jittor as jt
import numpy as np
import pytest

from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import backend_op

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')

norm = backend_op('multi_tensor_l2_norm')
scale = backend_op('multi_tensor_clip_scale')


def assert_device_value(x, expected, **kwargs):
    x.sync()
    assert x.location() == 'device'
    np.testing.assert_allclose(x.numpy(), expected, **kwargs)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16', 'float64'])
def test_chunked_sum_of_squares_and_scale(dtype):
    # Cross a metadata batch boundary; include empty, tiny, tail and
    # multi-pass tiles, with the largest tensor beyond the per-tensor cap.
    sizes = [0, 5, 2049, 270337] + [i % 19 + 1 for i in range(130)]
    with jt.no_grad():
        grads = [jt.full((n,), .125, dtype=dtype) for n in sizes]
        total_sq = norm(grads, dtype == 'float64', False)
        if dtype == 'float64' and total_sq is None:
            pytest.skip('device has no native FP64')
        assert total_sq._producer_name() == 'rocm_multi_tensor_l2_norm'
        expected = sum(sizes) / 64.0
        assert_device_value(total_sq, expected, rtol=1e-13 if dtype == 'float64' else 1e-6)
        result = scale(grads, total_sq, (expected + 1e-6) / 2, 1e-6)
        assert result is not None
        jt.sync(result, True)
        for n, out in zip(sizes, result):
            assert out.numel() == n
            if n:
                got = out.float32() if dtype == 'bfloat16' else out
                assert_device_value(got, np.full(n, .0625), rtol=1e-6)


def test_mixed_l2_rounds_narrow_tensor_norms():
    with jt.no_grad():
        grads = [jt.full((2049,), .125, dtype=dt)
                 for dt in ('float32', 'float16', 'bfloat16')]
        per_tensor = np.sqrt(2049.) / 8.
        rounded = [per_tensor, float(np.float16(per_tensor)),
                   jt.array(per_tensor).bfloat16().float32().item()]
        total = norm(grads)
        assert_device_value(total, np.linalg.norm(rounded), rtol=1e-6)
        outs = scale(grads, total, .5)
        assert outs is not None
        jt.sync(outs, True)
        for x, out in zip(grads, outs):
            coef = jt.array(.5 / (np.linalg.norm(rounded) + 1e-6)).cast(x.dtype).float32().item()
            assert_device_value(out.float32(), np.full(2049, .125 * coef), rtol=1e-6)


def test_empty_and_unaligned_inputs():
    with jt.no_grad():
        empty = jt.empty((0, 2), dtype='float32')
        empty2 = jt.empty((0, 3), dtype='float32')
        assert norm([]) is None
        assert_device_value(norm([empty, empty2]), 0.)
        with jt.flag_scope(use_temp_allocator=0):
            total_empty = norm([empty, empty2])
            assert_device_value(total_empty, 0.)
            scaled_empty = scale([empty, empty2], total_empty, .5)
            assert scaled_empty is not None and len(scaled_empty) == 2
            jt.sync(scaled_empty, True)
        empty3 = jt.empty((0, 2), dtype='float32').sync()
        empty4 = jt.empty((0, 3), dtype='float32').sync()
        jt.sync_all(True)
        assert jt.core.graph_capture_begin()
        try:
            cap_total = norm([empty3, empty4])
            cap_outs = scale([empty3, empty4], cap_total, .5)
            assert cap_outs is not None
            jt.sync([cap_total, *cap_outs], False, False)
        finally:
            graph = jt.core.graph_capture_end()
        assert graph, jt.core.graph_capture_refusal()
        try:
            jt.core.graph_launch(graph)
            assert_device_value(cap_total, 0.)
        finally:
            jt.core.graph_release(graph)
        vals = np.arange(4099, dtype=np.float32) / 4096
        base = jt.array(np.r_[1., vals].astype('float32'))
        # A dense offset view is legal for a read, but not for an in-place
        # write by this slot (the ordinary updater owns view writeback).
        x = base[1:]
        assert_device_value(norm([x, empty]), np.linalg.norm(vals), rtol=2e-6)
        assert scale([x], norm([x]), 1.) is None


def test_clip_slots_hip_graph_replay_reads_live_gradients():
    with jt.no_grad():
        xs = [jt.full((4099,), 1.), jt.full((17,), 2.)]
        jt.sync(xs, True)
        feed = [jt.full(x.shape, .25 * (i + 1)) for i, x in enumerate(xs)]
        jt.sync(feed, True)
        assert jt.core.graph_capture_begin()
        try:
            total = norm(xs)
            outputs = scale(xs, total, .5)
            assert outputs is not None
            jt.sync([total, *outputs], False, False)
        finally:
            graph = jt.core.graph_capture_end()
        assert graph, jt.core.graph_capture_refusal()
        try:
            for step in range(2):
                if step:
                    for x, value in zip(xs, feed):
                        x._copy_into(value)
                jt.core.graph_launch(graph)
                total_expected = np.sqrt(4099 + 17 * 4) * (.25 if step else 1.)
                assert_device_value(total, total_expected, rtol=2e-6)
                for i, out in enumerate(outputs):
                    v = (i + 1) * (.25 if step else 1.) * .5 / (total_expected + 1e-6)
                    assert_device_value(out, np.full(out.numel(), v), rtol=2e-6)
        finally:
            jt.core.graph_release(graph)
