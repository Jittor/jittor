"""Generated flat loop launch and tail coverage on real ROCm devices."""

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


@pytest.mark.parametrize('block', [64, 128, 256, 512])
@pytest.mark.parametrize('length', [3, 1031, 65537])
@pytest.mark.parametrize('offset', [0, 1])
def test_vector_grid_and_tail(block, length, offset):
    raw = np.arange(length + offset, dtype=np.float32)
    with jt.no_grad(), jt.flag_scope(vectorize_flat_loops=1):
        x = jt.array(raw).sync()[offset:]
        y = x * 2 + 1
        y.compile_options = {'cuda_thread_num': block}
        y.sync()
        assert y.location() == 'device'
        np.testing.assert_array_equal(y.numpy(), raw[offset:] * 2 + 1)


@pytest.mark.parametrize('block', [64, 128, 256, 512])
def test_vector_grid_masked_broadcast_and_gradient(block):
    rng = np.random.default_rng(81)
    raw = rng.normal(size=(17, 62)).astype(np.float32)
    bias = rng.normal(size=(31,)).astype(np.float32)
    x = jt.array(raw).sync()
    b = jt.array(bias).sync()
    view = x[:, 1::2]
    y = jt.where(view > 0, view * 2 + b, view - b)
    y.compile_options = {'cuda_thread_num': block}
    dx, db = jt.grad(y.sum(), [x, b])
    v = raw[:, 1::2]
    expected = np.where(v > 0, v * 2 + bias, v - bias)
    expected_dx = np.zeros_like(raw)
    expected_dx[:, 1::2] = np.where(v > 0, 2, 1)
    for actual, ref in ((y, expected), (dx, expected_dx), (db, np.where(v > 0, 1, -1).sum(0))):
        actual.sync()
        assert actual.location() == 'device'
        np.testing.assert_allclose(actual.numpy(), ref, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('width', [16, 19, 24])
@pytest.mark.parametrize('layout', ['aligned', 'offset', 'reversed'])
def test_strided_flat_coordinates(dtype, width, layout):
    # Distinct broadcast axes, permuted outer dimensions, and a live signed
    # innermost stride. Integer-valued inputs keep narrow arithmetic exact.
    rng = np.random.default_rng(42)
    a = rng.integers(-3, 4, size=(3, 5, 7, 1)).astype(np.float32)
    b = rng.integers(-3, 4, size=(1, 7, 5, width + (layout != 'aligned'))).astype(np.float32)
    sl = slice(None) if layout == 'aligned' else slice(1, None) if layout == 'offset' else slice(None, 0, -1)
    av = jt.array(a).cast(dtype).sync().transpose(0, 2, 1, 3).broadcast((3, 7, 5, width))
    bv = jt.array(b).cast(dtype).sync()[..., sl].broadcast((3, 7, 5, width))
    ar = a.transpose(0, 2, 1, 3)
    br = b[..., sl]
    with jt.no_grad():
        for actual, ref in ((av + bv, ar + br), (-bv, -br + np.zeros_like(ar)),
                            (jt.where(av > 0, bv, -av), np.where(ar > 0, br, -ar)),
                            (av * 2 + bv, ar * 2 + br)):
            actual.sync()
            assert actual.location() == 'device'
            np.testing.assert_array_equal(actual.float32().numpy(), ref)


@pytest.mark.parametrize('vectorize', [0, 1])
def test_strided_flat_ternary_and_gradient(vectorize):
    rng = np.random.default_rng(43)
    raw = rng.integers(-3, 4, size=(5, 3, 1)).astype(np.float32)
    rhs = rng.integers(-3, 4, size=(1, 3, 20)).astype(np.float32)
    condition = rng.integers(0, 2, size=(5, 1, 20)).astype(bool)
    a, b = jt.array(raw).sync(), jt.array(rhs).sync()
    c = jt.array(condition).sync().broadcast((5, 3, 20))
    with jt.flag_scope(vectorize_flat_loops=vectorize):
        y = jt.ternary(c, a.broadcast(c.shape), b.broadcast(c.shape))
        da, db = jt.grad(y.sum(), [a, b])
        mask = np.broadcast_to(condition, (5, 3, 20))
        for actual, ref in ((y, np.where(mask, raw, rhs)),
                            (da, mask.sum(axis=2, keepdims=True)),
                            (db, (~mask).sum(axis=0, keepdims=True))):
            actual.sync()
            assert actual.location() == 'device'
            np.testing.assert_array_equal(actual.numpy(), ref)


def test_strided_flat_int64_storage_span():
    # A tiny logical tensor with a physical span beyond INT32_MAX. uint8
    # keeps the backing allocation to 3 GiB, rather than a huge output.
    with jt.no_grad():
        base = jt.zeros((3, 1 << 30), dtype='uint8').sync()
        view = base[:, :16]
        assert tuple(view._storage_strides()) == (1 << 30, 1)
        out = view.int32() + 7
        out.sync()
        assert out.location() == 'device'
        np.testing.assert_array_equal(out.numpy(), np.full((3, 16), 7, np.int32))


def test_strided_flat_graph_live_metadata():
    def workload(a, b):
        return a.transpose(0, 2, 1, 3).broadcast(b.shape) * 2 + b[..., ::-1]

    with jt.no_grad():
        cap = jt.capture_step(workload, record=True)
        try:
            for i in range(6):
                a = np.arange(3*5*7, dtype=np.float32).reshape(3, 5, 7, 1) + i
                b = np.arange(3*7*5*16, dtype=np.float32).reshape(3, 7, 5, 16) - i
                y = cap(jt.array(a).sync(), jt.array(b).sync()).sync()
                assert y.location() == 'device'
                np.testing.assert_array_equal(y.numpy(), a.transpose(0, 2, 1, 3)*2 + b[..., ::-1])
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()


def test_backend_indexing_pch():
    # Backend indexing TUs carry registry-provided -I flags and composed
    # sources have a leading #line. Neither should disable the local PCH.
    from pathlib import Path

    raw = np.arange(3 * 17 * 7, dtype=np.float32).reshape(3, 17, 7)
    values = np.arange(17, dtype=np.float32).reshape(1, 17, 1)
    expected = raw.copy()
    expected[:, :, -2:-1] = values
    with jt.no_grad(), jt.flag_scope(use_jit_pch=1, backend_fallback='error'):
        x = jt.array(raw).sync()
        v = jt.array(values).sync()
        x[:, :, -2:-1] = v
        assert x.sync().location() == 'device'
        np.testing.assert_array_equal(x.numpy(), expected)
        # Materialize a mixed advanced/basic slice, not a pure storage view.
        ids = jt.array([2, 0], dtype='int64').sync()
        y = x[ids, 1::2, ::2].sync()
        assert y.location() == 'device'
        np.testing.assert_array_equal(y.numpy(), expected[[2, 0], 1::2, ::2])
        jit_dir = Path(jt.compiler.cache_path) / 'jit'
        for op in ('setitem', 'getitem'):
            commands = []
            for source in jit_dir.glob(op + '__*.cc'):
                if '#define JIT_cuda 1' not in source.read_text():
                    continue
                key = source.with_suffix('.so.key')
                if key.is_file():
                    commands.append(key.read_text().splitlines()[0])
            assert any('-Xarch_device --include=' in cmd and
                       '-Xarch_host --include=' in cmd for cmd in commands), op


def test_vector_grid_hip_graph_replay():
    def workload(x):
        y = x * 2 + 1
        y.compile_options = {'cuda_thread_num': 128}
        return y

    with jt.no_grad():
        cap = jt.capture_step(workload, record=True)
        try:
            for i in range(6):
                raw = np.arange(1031, dtype=np.float32) + i
                y = cap(jt.array(raw).sync()).sync()
                assert y.location() == 'device'
                np.testing.assert_array_equal(y.numpy(), raw * 2 + 1)
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()
