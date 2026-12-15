"""ROCm runtime, async execution, streams, cumsum, and arg-reduction tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_runtime.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.backend_libraries import get_library_ops
from jittor._runtime import forbid_backend_fallbacks




@pytest.fixture(autouse=True)
def native_rocm():
    with jt.runtime.scope(use_rocm=1, use_parallel_op_compiler=0):
        with forbid_backend_fallbacks():
            yield
            jt.sync_all(True)


def assert_device_value(value, expected, **tolerances):
    value.sync()
    assert value.location() == "device"
    assert value.device_id >= 0
    np.testing.assert_allclose(value.numpy(), expected, **tolerances)


def test_kept_replay_skips_only_materialized_copy_buffers():
    with jt.no_grad(), jt.flag_scope(auto_flush_ops=0):
        source = jt.array(np.arange(64, dtype='float32'))
        feed = jt.ones_like(source)
        jt.sync([feed, source], True, False)
        value = feed * 3 + 2
        out = jt.empty(value.shape, value.dtype)
        out.sync(False, False)
        with jt.flag_scope(keep_graph=2):
            value.sync(False, False)
            before = jt.flags.exec_called
            jt.sync([feed, source, out], False, False)
            assert jt.flags.exec_called == before
            feed._copy_into(source)
            value.sync(False, False)
            assert jt.flags.exec_called > before
            out._copy_into(value, False)
        assert_device_value(out, np.arange(64, dtype='float32') * 3 + 2,
                            rtol=0, atol=0)


@pytest.mark.parametrize('size', [0, 1, 3, 7, 15, 17, 255, 1048593])
@pytest.mark.parametrize('offset', [0, 1, 16])
def test_rocm_d2d_byte_copy(size, offset):
    raw = np.random.default_rng(18).integers(0, 256, size=size + offset + 16, dtype=np.uint8)
    with jt.no_grad():
        source = jt.array(raw).cuda()
        destination = jt.array(np.zeros_like(raw)).cuda()
        src = source[offset:offset + size]
        dst = destination[offset:offset + size]
        jt.sync([src, dst], True)
        dst._copy_into(src)
        expected = np.zeros_like(raw)
        expected[offset:offset + size] = raw[offset:offset + size]
        np.testing.assert_array_equal(destination.numpy(), expected)
        copied = src.clone()
        assert_device_value(copied, raw[offset:offset + size], rtol=0, atol=0)


def test_rocm_large_overlapping_copy_is_rejected():
    raw = np.arange(1048594, dtype=np.int32).astype(np.uint8)
    with jt.no_grad():
        base = jt.array(raw).cuda()
        src, dst = base[:-1], base[1:]
        jt.sync([src, dst], True)
        with pytest.raises(RuntimeError, match='overlap'):
            dst._copy_into(src)
        np.testing.assert_array_equal(base.numpy(), raw)


def test_rocm_native_empty_then_copy_owns_storage():
    with jt.no_grad(), jt.flag_scope(auto_flush_ops=0):
        raw = np.arange(77, dtype=np.int32).reshape(7, 11)
        base = jt.array(raw).cuda()
        source = base[2:6, :]
        target = jt.empty(source.shape, dtype=source.dtype)
        jt.sync([target, source], False, False)
        target._copy_into(source, False)
        assert_device_value(target, raw[2:6], rtol=0, atol=0)
        source._copy_into(jt.zeros_like(source))
        assert_device_value(target, raw[2:6], rtol=0, atol=0)
        raw[2:6] = 0
        assert_device_value(base, raw, rtol=0, atol=0)


def test_rocm_large_copy_capture_replay():
    with jt.no_grad():
        cap = jt.capture_step(lambda x: x.clone(), record=True)
        try:
            results = []
            for i in range(6):
                x = jt.full((262149,), i, dtype='int32').cuda()
                x.sync()
                y = cap(x)
                y.sync()
                results.append(y)
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap.graph_refused
            for i, y in enumerate(results):
                assert_device_value(y, np.full(262149, i, dtype=np.int32), rtol=0, atol=0)
        finally:
            cap.invalidate()


def test_rocm_hip_graph_capture_and_live_random_replay():
    assert jt.core.graph_capture_supported()

    def step(x):
        return [x * 2.0 + jt.random(x.shape)]

    cap = jt.capture_step(step, record=True)
    try:
        x = jt.full((8, 8), 3.0, dtype='float32')
        draws = [cap(x)[0].numpy() for _ in range(7)]
        assert cap.refused is None
        assert cap.stats['graph'] > 0, cap._graph_refused
        for a, b in zip(draws, draws[1:]):
            assert not np.allclose(a, b)
        for d in draws:
            assert ((d >= 6.0) & (d < 7.0)).all()
    finally:
        cap.invalidate()


def test_rocm_native_fast_graph_replay_preserves_snapshots(monkeypatch):
    def step(x, y):
        return x * 2 + y, x - y

    with jt.no_grad():
        cap = jt.capture_step(step, record=True)
        try:
            x = jt.full((64, 64), 3.0)
            y = jt.full((64, 64), 1.0)
            jt.sync([x, y], True)
            for _ in range(8):
                jt.sync(cap(x, y), True)
            assert cap._fast_replay is not None

            def unexpected_slow_replay(*args, **kwargs):
                pytest.fail('eligible ROCm replay fell back to the Python executor')

            monkeypatch.setattr(cap, '_replay', unexpected_slow_replay)
            results = []
            for i in range(4):
                a = jt.full((64, 64), float(i))
                b = jt.full((64, 64), float(i + 1))
                jt.sync([a, b], True)
                results.append(cap(a, b))
            # Keep all results alive across subsequent replays. The recorded
            # graph reuses its buffers, but the public results must not alias.
            for i, (first, second) in enumerate(results):
                assert_device_value(first, np.full((64, 64), 3 * i + 1))
                assert_device_value(second, np.full((64, 64), -1))
        finally:
            cap.invalidate()


def test_rocm_graph_private_output_alias_with_live_views(monkeypatch):
    with jt.no_grad():
        cap = jt.capture_step(lambda x: (x * 2 + 1, x.reshape(8, 8)), record=True)
        try:
            x = jt.zeros((64,), dtype='float32').cuda()
            for _ in range(8):
                jt.sync(cap(x), True)
            assert cap._fast_replay is not None
            # Computed non-view outputs alias their retained graph roots directly
            # instead of recording an extra copy, while an output viewing the
            # staged input keeps an isolated slot so direct-output replay cannot
            # alias or mutate the staged input buffer.
            assert cap._capture.outputs[0]._same_step_storage(cap._graph_out[0])
            assert not cap._capture.outputs[1]._same_step_storage(cap._graph_out[1])
            def unexpected_slow_replay(*args, **kwargs):
                pytest.fail('eligible replay fell back to the executor')

            monkeypatch.setattr(cap, '_replay', unexpected_slow_replay)
            results = []
            for i in range(4):
                x._copy_into(jt.full((64,), float(i)))
                a, b = cap(x)
                results.append((a, b))
                assert_device_value(a, np.full((64,), 2 * i + 1))
                # Mutating a public output must not change the graph's input
                # slot or the next replay's output.
                a._copy_into(jt.full((64,), -1.0))
                assert_device_value(b, np.full((8, 8), i))
            cap.invalidate()
            for i, (a, b) in enumerate(results):
                assert_device_value(a, np.full((64,), -1.0))
                assert_device_value(b, np.full((8, 8), i))
        finally:
            cap.invalidate()


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32', 'float64', 'int32', 'int64'])
@pytest.mark.parametrize('index_dtype', ['int32', 'int64'])
@pytest.mark.parametrize('descending', [False, True])
def test_rocprim_block_argsort_exact_bits(dtype, index_dtype, descending):
    host_dtype = np.dtype('float32' if dtype == 'bfloat16' else dtype)
    bits_dtype = np.dtype(f'uint{host_dtype.itemsize * 8}')
    rng = np.random.default_rng(81)
    for width in (1, 63, 65, 257, 513, 1024, 1025, 2047, 2048, 2049):
        raw = rng.integers(-8, 9, size=(3, width)).astype(host_dtype)
        if width > 8:
            if host_dtype.kind == 'f':
                raw[:, :8] = [0.0, -0.0, np.nan, np.inf, -np.inf, -np.nan, 0.0, -0.0]
                if dtype != 'bfloat16':
                    raw.view(bits_dtype)[:, 2] |= 3  # Different NaN payloads, same sort key.
            else:
                limits = np.iinfo(host_dtype)
                raw[:, :4] = [limits.min, limits.max, limits.min, limits.max]
        x = jt.array(raw, dtype=dtype)
        indices, values = jt.argsort(x, descending=descending, dtype=index_dtype, stable=True)
        jt.sync([indices, values])
        assert indices.location() == values.location() == 'device'
        assert str(indices.dtype) == index_dtype and str(values.dtype) == dtype
        if dtype == 'bfloat16':
            raw = x.float32().numpy()
            actual = values.float32().numpy()
        else:
            actual = values.numpy()
        if host_dtype.kind == 'i':
            order = np.argsort(~raw if descending else raw, kind='stable')
        elif descending:
            order = np.lexsort((-raw, ~np.isnan(raw)), axis=-1)
        else:
            order = np.argsort(raw, kind='stable')
        np.testing.assert_array_equal(indices.numpy(), order)
        expected = np.take_along_axis(raw, order, axis=-1)
        np.testing.assert_array_equal(actual.view(bits_dtype), expected.view(bits_dtype))


def test_rocm_block_argsort_graph_replays_large_batch():
    shape = (4, 512, 2048)
    rng = np.random.default_rng(19)
    with jt.no_grad():
        cap = jt.capture_step(lambda x: jt.argsort(x, stable=True), record=True)
        try:
            for i in range(6):
                row = rng.permutation(shape[-1]).astype('float32') + i
                x = jt.array(np.broadcast_to(row, shape).copy())
                indices, values = cap(x)
                jt.sync([indices, values])
                if i >= 4:
                    assert indices.location() == values.location() == 'device'
                    np.testing.assert_array_equal(indices.numpy(), np.broadcast_to(np.argsort(row), shape))
                    np.testing.assert_array_equal(values.numpy(), np.broadcast_to(np.sort(row), shape))
            assert cap.refused is None
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()


def test_rocm_topk_graph_replays_large_batch_under_torch_shim():
    # Frontend composition is process-wide. Keep the native test process native.
    from _helpers.child_process import run_child_script
    result = run_child_script(r'''
import numpy as np
import jittor as jt
import torch
from jittor._runtime import forbid_backend_fallbacks

shape = (4, 512, 2048)
rng = np.random.default_rng(31)
with torch.no_grad(), forbid_backend_fallbacks():
    cap = jt.capture_step(lambda x: tuple(torch.topk(x, 16)), record=True)
    try:
        for i in range(6):
            row = rng.permutation(shape[-1]).astype('float32') + i
            x = torch.tensor(np.broadcast_to(row, shape).copy(), device='cuda')
            values, indices = cap(x)
            jt.sync([indices, values])
            if i >= 4:
                assert values.is_cuda and indices.is_cuda
                order = np.argsort(-row)[:16]
                np.testing.assert_array_equal(indices.cpu().numpy(), np.broadcast_to(order, (4, 512, 16)))
                np.testing.assert_array_equal(values.cpu().numpy(), np.broadcast_to(row[order], (4, 512, 16)))
        assert cap.refused is None
        assert cap.stats['graph'] > 0, cap.graph_refused
    finally:
        cap.invalidate()
''', env={'JITTOR_TORCH_SHIM': '1', 'REAL_TORCH_SITE': ''}, text=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout


def test_rocm_native_silu_provider_under_torch_shim():
    from _helpers.child_process import run_child_script
    result = run_child_script(r'''
import cProfile
import numpy as np
import types
import jittor as jt
import torch
from jittor._runtime import forbid_backend_fallbacks
from jittor._runtime.dispatch import override_kernel
from jittor.backends.rocm.kernels import hard_activation, pointwise

assert isinstance(hard_activation.silu, types.BuiltinFunctionType)
with torch.no_grad(), forbid_backend_fallbacks():
    for shape in ((3, 513), (2, 4, 256), (3, 769)):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            x = torch.tensor(np.linspace(-4, 4, np.prod(shape), dtype=np.float32)
                             .reshape(shape), device='cuda', dtype=dtype)
            expected = hard_activation.hard_activation(x, 'silu')
            prof = cProfile.Profile()
            with prof:
                actual = torch.nn.functional.silu(x)
            assert pointwise._code.__code__ not in {entry.code for entry in prof.getstats()}
            assert type(actual) is torch.Tensor and not actual.requires_grad
            assert actual._jt_silu_operand[0] is x
            actual.sync()
            assert actual.location() == 'device'
            np.testing.assert_array_equal(actual.float().cpu().numpy(),
                                          expected.float().cpu().numpy())
            with override_kernel('nn.silu.inference', 'rocm', lambda x: x + 1):
                np.testing.assert_array_equal(torch.nn.functional.silu(x).float().cpu().numpy(),
                                              (x + 1).float().cpu().numpy())
    # The fast provider must not bypass a replaced pointwise owner.
    original = pointwise.activation
    calls = []
    def observed(*args):
        calls.append(True)
        return original(*args)
    pointwise.activation = observed
    try:
        torch.nn.functional.silu(x).sync()
        assert calls == [True]
    finally:
        pointwise.activation = original
''', env={'JITTOR_TORCH_SHIM': '1', 'REAL_TORCH_SITE': ''}, text=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout


def test_rocm_wide_argsort_refusal_does_not_poison_compute_stream():
    width = 2049
    # Enough rows to take rocPRIM's segment partitioning path outside capture.
    row = np.random.default_rng(84).permutation(width).astype('float32')
    raw = np.broadcast_to(row, (1024, width)).copy()
    with jt.no_grad():
        cap = jt.capture_step(lambda x: jt.argsort(x, stable=True), record=True)
        try:
            for i in range(6):
                x = jt.array(raw + i)
                indices, values = cap(x)
                jt.sync([indices, values])
                if i >= 4:
                    np.testing.assert_array_equal(indices.numpy()[0], np.argsort(row))
                    np.testing.assert_array_equal(values.numpy()[-1], np.sort(row) + i)
            assert cap.stats['graph'] == 0
            assert cap.graph_refused == 'rocprim_argsort wide rows require host sync'
        finally:
            cap.invalidate()
        # A fresh same-stream D2D copy, then a host readback, must still work.
        src, dst = jt.full((16,), 3.0), jt.empty((16,))
        jt.sync([src, dst])
        dst._copy_into(src)
        assert_device_value(dst, np.full(16, 3.0), rtol=0, atol=0)


def test_rocm_sync_d2h_refusal_does_not_poison_compute_stream():
    with jt.no_grad():
        value = jt.full((1,), 3.0)
        value.sync()
        assert value.location() == 'device'
        assert jt.core.graph_capture_begin()
        try:
            with pytest.raises(RuntimeError, match='ROCm D2H copy during graph capture'):
                value._item_without_migration()
        finally:
            assert jt.core.graph_capture_end() == 0
        assert jt.core.graph_capture_refusal() == 'ROCm D2H copy during graph capture'
        assert value._item_without_migration() == 3.0


def test_rocm_native_eager_dispatch_preserves_matmul_gradients():
    with jt.flag_scope(eager_other_op_dispatch=1, async_execution=0):
        a = jt.full((3, 4), 2.0).start_grad()
        b = jt.full((4, 5), 3.0).start_grad()
        jt.sync([a, b])
        before = jt.core._eager_other_dispatch_count()
        out = get_library_ops('hipblas').hipblas_matmul(a, b, False, False)
        assert jt.core._eager_other_dispatch_count() == before + 1
        da, db = jt.grad(out.sum(), [a, b])
        assert_device_value(out, np.full((3, 5), 24.0), rtol=0, atol=0)
        assert_device_value(da, np.full((3, 4), 15.0), rtol=0, atol=0)
        assert_device_value(db, np.full((4, 5), 6.0), rtol=0, atol=0)


def test_rocm_fast_dense_fills_and_snapshot_preserve_storage():
    with jt.no_grad():
        x = jt.full((16,), 7.0).cuda()
        flag = jt.full((16,), False, dtype='bool').cuda()
        jt.sync([x, flag])
        snapshot = jt.core._try_snapshot_cuda_step_output(x, False)
        assert snapshot is not None
        saved_flag = flag.copy()
        assert x._try_fill_zero_cuda()
        assert flag._try_fill_bool_cuda(True)
        assert_device_value(x, np.zeros(16), rtol=0, atol=0)
        assert_device_value(snapshot, np.full(16, 7.0), rtol=0, atol=0)
        assert_device_value(saved_flag, np.zeros(16, dtype=bool), rtol=0, atol=0)
        assert_device_value(flag, np.ones(16, dtype=bool), rtol=0, atol=0)


def test_elementwise_reduction_and_gradient():
    x = jt.array([1.0, 2.0, 3.0])
    y = (x * 2 + 1).sqr().sum()
    gradient = jt.grad(y, x)
    assert_device_value(y, [83.0])
    assert_device_value(gradient, [12.0, 20.0, 28.0])


@pytest.mark.parametrize("values", [
    [-9, 3, 2, -4],
    [np.iinfo(np.int64).max - 2, 7, 0, 0],
    [-9, 3, 2, -4] * 4097,
])
def test_signed_int64_sum(values):
    raw = np.asarray(values, dtype="int64")
    result = jt.array(raw, dtype="int64").sum()
    assert str(result.dtype) == "int64"
    assert_device_value(result, raw.sum(dtype=np.int64))
    np.testing.assert_array_equal(result.numpy().reshape(-1), [raw.sum(dtype=np.int64)])


@pytest.mark.parametrize("count", [4, 65, 1025])
def test_fused_int64_mask_sum(count):
    raw = np.arange(count, dtype="int64") % 3
    # The same equality/cast/reduce used by batched generation's pad check.
    result = (jt.array(raw, dtype="int64") == 0).int64().sum()
    assert str(result.dtype) == "int64"
    assert_device_value(result, np.count_nonzero(raw == 0))
    np.testing.assert_array_equal(result.numpy().reshape(-1), [np.count_nonzero(raw == 0)])


@pytest.mark.parametrize("width", [4, 1024])
def test_embedding_gather_and_repeated_index_gradient(width):
    values = np.arange(16 * width, dtype="float32").reshape(16, width)
    indices = np.array([[1, 7, 1]], dtype="int64")
    x = jt.array(values)
    gathered = x[jt.array(indices).int64()]
    gradient = jt.grad(gathered.sum(), x)
    expected_gradient = np.zeros_like(values)
    np.add.at(expected_gradient, indices.ravel(), 1)
    assert_device_value(gathered, values[indices])
    assert_device_value(gradient, expected_gradient)


def test_indexed_update_keeps_unselected_elements():
    values = np.arange(32, dtype="float32").reshape(8, 4)
    indices = np.array([1, 7, 3], dtype="int64")
    updates = np.arange(12, dtype="float32").reshape(3, 4) * -2
    x = jt.array(values)
    x[jt.array(indices).int64()] = jt.array(updates)
    expected = values.copy()
    expected[indices] = updates
    assert_device_value(x, expected)


@pytest.mark.parametrize("shape,dim", [((1025,), 0), ((4, 129), 1), ((3, 9, 37), 2)])
def test_reductions_across_wavefronts(shape, dim):
    values = np.random.RandomState(7).normal(size=shape).astype("float32")
    x = jt.array(values)
    result = (x * 2).sum(dim)
    gradient = jt.grad(result.sum(), x)
    assert_device_value(result, (values * 2).sum(axis=dim), rtol=1e-5, atol=1e-5)
    assert_device_value(gradient, np.full_like(values, 2))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("trans_a,trans_b", [(False, False), (True, False),
                                           (False, True), (True, True)])
def test_hipblas_transposes_and_gradients(dtype, trans_a, trans_b):
    a = (np.arange(12).reshape(3, 4) / 10).astype(dtype)
    b = (np.arange(20).reshape(4, 5) / 10).astype(dtype)
    a_input, b_input = (a.T.copy() if trans_a else a), (b.T.copy() if trans_b else b)
    x, y = jt.array(a_input).cast(dtype), jt.array(b_input).cast(dtype)
    try:
        product = get_library_ops("hipblas").hipblas_matmul(x, y, trans_a, trans_b)
    except jt.JittorError as error:
        if dtype != "float64" or "ROCm device does not support true float64 computation" not in str(error):
            raise
        # Devices that report no double-precision arithmetic must reject the
        # request rather than return a single-precision result in FP64 storage.
        return
    dx, dy = jt.grad(product.sum(), [x, y])
    da, db = np.ones((3, 5), dtype=dtype) @ b.T, a.T @ np.ones((3, 5), dtype=dtype)
    assert_device_value(product, a @ b, rtol=1e-5, atol=1e-6)
    assert_device_value(dx, da.T if trans_a else da, rtol=1e-5, atol=1e-6)
    assert_device_value(dy, db.T if trans_b else db, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("reverse", [False, True])
def test_rocprim_scan(dtype, reverse):
    values = (np.arange(18).reshape(3, 6) - 5).astype(dtype)
    x = jt.array(values).cast(dtype)
    result = get_library_ops("rocprim").rocprim_cumsum(x, reverse)
    expected = np.cumsum(values[:, ::-1] if reverse else values, axis=-1)
    if reverse:
        expected = expected[:, ::-1]
    assert_device_value(result, expected)
    if dtype.startswith("float"):
        gradient = jt.grad(result.sum(), x)
        expected_gradient = np.tile(np.arange(1, 7) if reverse else np.arange(6, 0, -1), (3, 1))
        assert_device_value(gradient, expected_gradient)


@pytest.mark.parametrize("dtype", ["float32", "int64"])
@pytest.mark.parametrize("dim", [0, 1])
def test_public_cumsum_dispatch_and_axes(dtype, dim):
    values = np.arange(24).reshape(3, 8).astype(dtype)
    x = jt.array(values).cast(dtype)
    result = jt.cumsum(x, dim=dim)
    assert_device_value(result, np.cumsum(values, axis=dim))
    if dtype == "float32":
        gradient = jt.grad(result.sum(), x)
        counts = np.arange(values.shape[dim], 0, -1)
        expected = np.broadcast_to(counts[:, None] if dim == 0 else counts[None, :], values.shape)
        assert_device_value(gradient, expected)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("minimum", [False, True])
@pytest.mark.parametrize("dim", [0, 1])
def test_arg_reduction_values_indices_and_ties(dtype, minimum, dim):
    values = np.array([[2, 7, 7, -1], [2, -3, 4, -1], [1, 7, -3, -1]], dtype=dtype)
    x = jt.array(values).cast(dtype)
    indices, selected = jt.arg_reduce(x, "min" if minimum else "max", dim, False)
    expected = np.argmin(values, axis=dim) if minimum else np.argmax(values, axis=dim)
    expected_values = np.take_along_axis(values, np.expand_dims(expected, dim), dim).squeeze(dim)
    assert_device_value(indices, expected)
    assert_device_value(selected, expected_values)
    if dtype.startswith("float"):
        gradient = jt.grad(selected.sum(), x)
        expected_gradient = np.zeros_like(values)
        np.put_along_axis(expected_gradient, np.expand_dims(expected, dim), 1, dim)
        assert_device_value(gradient, expected_gradient)


@pytest.mark.parametrize("minimum", [False, True])
def test_arg_reduction_nan_and_keepdims(minimum):
    values = np.array([[1, np.nan, np.nan, 3], [-np.inf, 0, np.inf, np.inf]], dtype="float32")
    x = jt.array(values)
    indices, selected = jt.arg_reduce(x, "min" if minimum else "max", 1, True)
    expected = (np.argmin if minimum else np.argmax)(values, axis=1, keepdims=True)
    assert tuple(indices.shape) == (2, 1)
    assert_device_value(indices, expected)
    assert_device_value(selected, np.take_along_axis(values, expected, 1), equal_nan=True)


def test_arg_reduction_vocabulary_width_and_scalar():
    values = np.full((151936,), -3, dtype="float32")
    values[[17, 200, 151935]] = 8
    indices, selected = jt.arg_reduce(jt.array(values), "max", 0, False)
    assert tuple(indices.shape) == ()
    assert_device_value(indices, np.array(17))
    assert_device_value(selected, np.array(8))


@pytest.mark.parametrize('rows,width', [(1, 151936), (3, 65537), (17, 4096), (64, 262145)])
@pytest.mark.parametrize('dtype', ['float32', 'float64', 'int32', 'int64'])
@pytest.mark.parametrize('minimum', [False, True])
def test_wide_arg_reduction_preserves_first_extremum(rows, width, dtype, minimum):
    # Odd widths exercise varying vector alignments. Integer extrema differ
    # by one even beyond FP32's (or FP64's, for int64) exact integer range.
    base = {'int64': 1 << 56, 'int32': 1 << 28, 'float64': 1.0, 'float32': 0.0}[dtype]
    better = base - 1 if minimum else base + 1
    if dtype == 'float64':
        better = np.nextafter(base, better)
    raw = np.full((rows, width), base, dtype=dtype)
    raw[:, [1023, 1024, width-1]] = better
    if dtype.startswith('float') and rows > 1:
        raw[1] = 0
        raw[1, 0] = -0.
        nan_bits = ([0x7fc00044, 0xffc01122] if dtype == 'float32'
                    else [0x7ff8000000000044, 0xfff8000000001122])
        unsigned = 'uint32' if dtype == 'float32' else 'uint64'
        nans = np.array(nan_bits, dtype=unsigned).view(dtype)
        raw[2, [-2, -1]] = nans
        if rows > 3:
            raw[3, [width//2, -1]] = nans
            raw[4, [0, -1]] = nans
    with jt.no_grad():
        x = jt.array(raw, dtype=dtype)
        ids, vals = jt.arg_reduce(x, 'min' if minimum else 'max', -1, False)
        want = (np.argmin if minimum else np.argmax)(raw, axis=-1)
        chosen = raw[np.arange(rows), want]
        assert_device_value(ids, want)
        assert vals.sync().location() == 'device'
        bits = f'uint{raw.itemsize * 8}'
        np.testing.assert_array_equal(vals.numpy().view(bits), chosen.view(bits))


@pytest.mark.parametrize('minimum', [False, True])
def test_wide_segmented_arg_reduction_handles_live_offsets(minimum):
    # A segment wider than the nominal tile grid, dynamically empty segments,
    # and guard values outside the offsets that must never participate.
    width = 65537
    raw = np.full((3, width), -np.inf if minimum else np.inf, dtype='float32')
    fn = get_library_ops('rocprim').rocm_arg_reduce
    op = 'minimum' if minimum else 'maximum'
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        cap = jt.capture_step(lambda x, offsets: fn(x, offsets, op, False), record=True)
        try:
            for i in range(7):
                start, boundary, end = 1+i, width*2+i, width*3-9+i
                offsets = np.array([start, boundary, boundary, end] if i % 2
                                   else [start, start, boundary, end], dtype='int32')
                data = raw.copy()
                data.flat[start:end] = 0
                data.flat[[boundary-2, boundary-1, end-1]] = -1 if minimum else 1
                ids, vals = cap(jt.array(data), jt.array(offsets))
                first = boundary-2-start
                expected = [first, -1, end-1-boundary] if i % 2 else [-1, first, end-1-boundary]
                assert_device_value(ids, np.asarray(expected))
                assert_device_value(vals, (np.asarray(expected) >= 0) * (-1 if minimum else 1))
            assert cap.stats['graph'] > 0, cap.graph_refused
        finally:
            cap.invalidate()


def test_wide_arg_reduction_through_torch_shim():
    from _helpers.child_process import run_child_script

    result = run_child_script(r'''
import numpy as np
import jittor
import torch
from jittor._runtime import forbid_backend_fallbacks

raw = np.zeros((3, 65537), dtype='float32')
raw[:, [1023, 1024]] = 4
raw[:, [-2, -1]] = -2
raw[1, [2000, -1]] = np.nan
with torch.no_grad(), forbid_backend_fallbacks():
    x = torch.tensor(raw, dtype=torch.float32, device='cuda')
    for op, reference in ((torch.argmax, np.argmax), (torch.argmin, np.argmin)):
        ids = op(x, dim=-1, keepdim=True)
        assert ids.is_cuda and ids.dtype == torch.int64
        np.testing.assert_array_equal(ids.cpu().numpy(), reference(raw, axis=-1, keepdims=True))
''', env={'JITTOR_TORCH_SHIM': '1', 'REAL_TORCH_SITE': ''}, text=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout


def test_wide_arg_reduce_backward_scatters_to_first_tie():
    width = 65537
    raw = np.zeros((3, width), dtype='float32')
    raw[0, [1023, 1024]] = 1
    raw[1, [width//2, -1]] = 2
    raw[2, [-2, -1]] = 3
    x = jt.array(raw).start_grad()
    _, selected = jt.argmax(x, -1)
    seed = jt.array([2., -3., 4.])
    dx = jt.grad((selected * seed).sum(), x)
    want = np.zeros_like(raw)
    want[np.arange(3), raw.argmax(-1)] = np.array([2., -3., 4.])
    assert_device_value(dx, want)


def test_public_matmul_training_steps_match_numpy():
    inputs = (np.arange(12).reshape(4, 3) / 12).astype("float32")
    target = (inputs @ np.array([[1.0], [-2.0], [3.0]], dtype="float32"))
    reference = np.zeros((3, 1), dtype="float32")
    x, y, weight = jt.array(inputs), jt.array(target), jt.array(reference.copy())
    for _ in range(5):
        prediction = jt.matmul(x, weight)
        loss = (prediction - y).sqr().mean()
        gradient = jt.grad(loss, weight)
        reference -= 0.1 * (2 / len(inputs)) * inputs.T @ (inputs @ reference - target)
        weight.assign(weight - 0.1 * gradient)
        assert_device_value(weight, reference, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["uniform", "normal"])
@pytest.mark.parametrize("count", [1, 31, 4097])
def test_random_seed_replay_and_odd_lengths(dtype, kind, count):
    jt.set_seed(123)
    first = jt.random((count,), dtype=dtype, type=kind)
    second = jt.random((count,), dtype=dtype, type=kind)
    # Reseed before materializing: earlier lazy draws retain their own spans.
    jt.set_seed(123)
    replay = jt.random((count,), dtype=dtype, type=kind)
    replay_second = jt.random((count,), dtype=dtype, type=kind)
    first.sync()
    assert first.location() == "device"
    assert str(first.dtype) == dtype
    values = first.numpy()
    np.testing.assert_array_equal(replay.numpy(), values)
    np.testing.assert_array_equal(replay_second.numpy(), second.numpy())
    assert not np.array_equal(values, second.numpy())
    assert np.isfinite(values).all()
    if kind == "uniform":
        assert ((values >= 0) & (values < 1)).all()
    if count == 4097:
        assert abs(values.mean() - (0.5 if kind == "uniform" else 0)) < 0.1
        assert abs(values.std() - (np.sqrt(1 / 12) if kind == "uniform" else 1)) < 0.1


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("kind", ["uniform", "normal"])
def test_generator_state_and_split_draws(dtype, kind):
    generator = jt.Generator("cuda").manual_seed(987)
    state = generator.get_state()
    n, m = (5, 7) if dtype == "float32" and kind == "uniform" else (6, 8)
    first = jt.random((n,), dtype=dtype, type=kind, generator=generator)
    advanced = generator.get_state()
    second = jt.random((m,), dtype=dtype, type=kind, generator=generator)
    assert advanced != state
    generator.set_state(state)
    combined = jt.random((n + m,), dtype=dtype, type=kind, generator=generator)
    assert_device_value(combined, np.concatenate([first.numpy(), second.numpy()]), rtol=0, atol=0)
    generator.set_state(advanced)
    resumed = jt.random((m,), dtype=dtype, type=kind, generator=generator)
    assert_device_value(resumed, second.numpy(), rtol=0, atol=0)


def test_empty_random_and_linear_initialization():
    for kind in ("uniform", "normal"):
        for dtype in ("float32", "float64"):
            empty = jt.random((0,), dtype=dtype, type=kind)
            assert empty.numpy().shape == (0,)
    jt.set_seed(7)
    model = jt.nn.Sequential(jt.nn.Linear(3, 4), jt.nn.Relu(), jt.nn.Linear(4, 1))
    x = jt.array((np.arange(12).reshape(4, 3) / 12).astype("float32"))
    target = jt.array([[0.0], [0.5], [1.0], [1.5]])
    losses = []
    for _ in range(8):
        loss = (model(x) - target).sqr().mean()
        losses.append(float(loss.item()))
        parameters = model.parameters()
        for parameter, gradient in zip(parameters, jt.grad(loss, parameters)):
            parameter.assign(parameter - 0.1 * gradient)
        jt.sync_all(True)
        assert all(parameter.location() == "device" for parameter in parameters)
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_low_precision_gemm_linear_batched_and_gradients(dtype):
    from jittor._runtime.dispatch import select_kernel
    rng = np.random.RandomState(178)
    a = jt.array(rng.normal(size=(2, 5, 8)).astype("float32")).cast(dtype)
    b = jt.array(rng.normal(size=(8, 7)).astype("float32")).cast(dtype)
    w = jt.array(rng.normal(size=(2, 8, 7)).astype("float32")).cast(dtype)
    ah, bh, wh = (v.numpy().astype("float32") for v in (a, b, w))
    assert select_kernel("matmul", a, b, False, False) is not None
    assert select_kernel("batched_matmul", a, w, False, False) is not None
    product = jt.matmul(a, b)
    batched = jt.matmul(a, w)
    da, db = jt.grad(product.sum(), [a, b])
    expected_da = np.ones((2, 5, 7), dtype="float32") @ bh.T
    expected_db = ah.reshape(-1, 8).T @ np.ones((10, 7), dtype="float32")
    tol = 0.008 if dtype == "bfloat16" else 0.002
    for result, expected in ((product, ah @ bh), (batched, ah @ wh),
                             (da, expected_da), (db, expected_db)):
        assert str(result.dtype) == dtype
        assert_device_value(result, expected, rtol=tol, atol=tol)
    elementwise = jt.nn.relu(a + a)
    assert_device_value(elementwise, np.maximum(2*ah, 0), rtol=tol, atol=tol)


def test_native_int8_gemm_uses_int32_accumulation():
    from jittor._runtime.dispatch import select_kernel
    rng = np.random.RandomState(179)
    a = rng.randint(-13, 14, size=(19, 32)).astype("int8")
    b = rng.randint(-13, 14, size=(32, 23)).astype("int8")
    x, y = jt.array(a), jt.array(b)
    provider = select_kernel("int8_matmul", x, y, False, False)
    assert provider is not None
    out = provider(x, y, False, False)
    assert str(out.dtype) == "int32"
    assert_device_value(out, a.astype("int32") @ b.astype("int32"), rtol=0, atol=0)


def test_bfloat16_amp_reduction_atomic_add():
    a = jt.ones((2, 8, 64, 17), dtype="float32")
    b = jt.ones_like(a)
    with jt.flag_scope(amp_reg=jt.amp_flags.prefer_bfloat16 | jt.amp_flags.keep_reduce):
        result = (a * b).sum(2)
        assert_device_value(result, np.full((2, 8, 17), 64), rtol=0, atol=0)


def test_rocm_bfloat16_unary_math_and_cross_half_casts():
    raw = np.array([0.25, 0.5, 1., 2., 4.], dtype="float32")
    with jt.no_grad():
        x = jt.array(raw).bfloat16()
        with jt.flag_scope(amp_reg=jt.amp_flags.prefer_bfloat16):
            for op, ref in ((jt.log, np.log), (jt.sqrt, np.sqrt), (jt.exp, np.exp)):
                result = op(x)
                assert_device_value(result, ref(raw), rtol=0.008, atol=0.002)
        assert_device_value(x.float16().bfloat16(), raw, rtol=0, atol=0)


def test_rocm_fused_adamw_host_corrections_and_outputs():
    from jittor._runtime.dispatch import select_kernel
    rng = np.random.RandomState(195)
    entries, refs = [], []
    for size, steps in ((17, 0), (32, 4), (9, 0)):
        p = rng.normal(size=size).astype("float32")
        m = rng.normal(size=size).astype("float32") / 10
        v = rng.uniform(.01, .1, size=size).astype("float32")
        g = rng.normal(size=size).astype("float32") / 10
        entries.append((*[jt.array(t).stop_grad() for t in (p, m, v, g)], steps))
        step = steps + 1
        new_m = .9*m + .1*g
        new_v = .999*v + .001*g*g
        new_p = p*(1-.001*.01) - new_m*(.001/(1-.9**step))/(np.sqrt(new_v)/np.sqrt(1-.999**step)+1e-8)
        refs.append((new_p, new_m, new_v))
    with jt.no_grad():
        provider = select_kernel("optim.adamw_fused", entries)
        assert provider is not None
        result = provider(entries, .001, .9, .999, .01, 1e-8)
        for triplet, expected in zip(result, refs):
            for actual, ref in zip(triplet, expected):
                assert_device_value(actual, ref, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("batched", [False, True])
def test_rocm_half_gemm_accepts_wide_upstream_gradient(dtype, batched):
    a = np.arange(24, dtype="float32").reshape(2,3,4) / 16
    b = np.arange(40, dtype="float32").reshape(2,4,5) / 32
    if not batched:
        b = b[0]
    x, y = jt.array(a).cast(dtype), jt.array(b).cast(dtype)
    prod = jt.matmul(x, y)
    seed = jt.array(np.ones((2,3,5), dtype="float32"))
    dx, dy = jt.grad((prod * seed).sum(), [x, y])
    expected_x = np.ones((2,3,5), dtype="float32") @ np.swapaxes(b,-1,-2)
    expected_y = (np.swapaxes(a,-1,-2) @ np.ones((2,3,5),dtype="float32")
                  if batched else a.reshape(-1,4).T @ np.ones((6,5),dtype="float32"))
    assert_device_value(dx, expected_x, rtol=0.008, atol=0.001)
    assert_device_value(dy, expected_y, rtol=0.008, atol=0.001)


@pytest.mark.parametrize('width', [3, 17, 32, 63, 128])
@pytest.mark.parametrize('minimum', [False, True])
def test_short_row_arg_reduction_keeps_first_nan_and_tied_index(width, minimum):
    # A partial final workgroup, NaNs in different logical lanes, ties across
    # a 32-lane boundary, and a signed-zero tie. Verify indices and original
    # value bits (including the sign of zero and payload of the first NaN).
    rng = np.random.default_rng(width)
    rows = 1031
    raw = rng.integers(-7, 8, (rows, width)).astype('float32')
    raw[0] = 0
    raw[0, 0] = -0.
    if width > 32:
        raw[1] = 0
        raw[1, [2, 32]] = -100 if minimum else 100
    raw[2, -1] = np.inf if minimum else -np.inf
    raw[3, [1, width-1]] = np.asarray([0x7fc00044, 0xffc01122], dtype='uint32').view('float32')
    x = jt.array(raw)
    ids, vals = jt.arg_reduce(x, 'min' if minimum else 'max', 1, False)
    want = (np.argmin if minimum else np.argmax)(raw, axis=-1)
    jt.sync([ids, vals]); assert ids.location() == vals.location() == 'device'
    np.testing.assert_array_equal(ids.numpy(), want)
    np.testing.assert_array_equal(vals.numpy().view('uint32'), raw[np.arange(rows), want].view('uint32'))
    grad = jt.grad(vals.sum(), x)
    expect = np.zeros_like(raw); expect[np.arange(rows), want] = 1
    assert_device_value(grad, expect)


# ========================================================================
# test_rocm_async_execution.py
# ========================================================================

import ctypes
import numpy as np
import pytest
import jittor as jt
from jittor._runtime import forbid_backend_fallbacks



def test_inference_handovers_match_inline_results_and_host_reads():
    rng = np.random.RandomState(97)
    raw = rng.normal(size=(32, 32)).astype('float32') / 8
    weight = rng.normal(size=(32, 32)).astype('float32') / 8
    before_fallback = jt.core.backend_fallback_count()
    with jt.runtime.scope(use_rocm=1, use_parallel_op_compiler=0), forbid_backend_fallbacks():
        x, w = jt.array(raw), jt.array(weight)
        jt.sync_all(True)
        outputs = []
        for async_on in (0, 1):
            with jt.flag_scope(async_execution=async_on, auto_flush_ops=23,
                               auto_flush_bytes=0, async_min_caller_us=0, auto_graph_replay=0), jt.no_grad():
                before = jt.core.async_exec_batches()
                value, checkpoints, kept = x, [], []
                for i in range(40):
                    transformed = jt.tanh(value * 0.5 + 0.25)
                    # A live result with no consumer is a submission root;
                    # the single consumed chain alone has none at the
                    # holder-construction boundary. Read every kept result.
                    kept.append(jt.matmul(transformed, w))
                    value = jt.matmul(transformed, w)
                    if i in (9, 23):
                        checkpoints.append(value.numpy().copy())
                value.sync()
                assert value.location() == 'device'
                outputs.append((value.numpy().copy(), checkpoints + [v.numpy().copy() for v in kept]))
                ran = jt.core.async_exec_batches() - before
                assert ran > 0 if async_on else ran == 0
        for actual, expected in zip(outputs[1][1] + [outputs[1][0]],
                                    outputs[0][1] + [outputs[0][0]]):
            np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
        ref = raw.copy()
        for actual in outputs[1][1][-40:]:
            ref = np.tanh(ref * 0.5 + 0.25) @ weight
            np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-5)
        np.testing.assert_allclose(outputs[1][0], ref, rtol=2e-5, atol=2e-5)
    assert jt.core.backend_fallback_count() == before_fallback


def test_new_host_thread_binds_the_runtime_device():
    # A second Python thread disables future handovers in its process. Keep
    # this device-binding check in a child so the inference tests retain the
    # same single-caller contract as user inference.
    from _helpers.child_process import run_child_script
    result = run_child_script(r'''
import ctypes
from concurrent.futures import ThreadPoolExecutor
import jittor as jt
sdk = ctypes.CDLL('libamdhip64.so')
sdk.hipGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
sdk.hipGetDevice.restype = ctypes.c_int
for device in range(jt.core.backend_device_count('rocm')):
    with jt.runtime.scope(use_rocm=1, device_id=device):
        def check():
            assert jt.current_device() == device
            actual = ctypes.c_int(-1)
            assert sdk.hipGetDevice(ctypes.byref(actual)) == 0
            assert actual.value == device
        with ThreadPoolExecutor(1) as pool:
            pool.submit(check).result()
print('HIP_THREAD_DEVICE_OK')
''', timeout=180, text=True, merge_stderr=True)
    assert result.returncode == 0, result.stdout
    assert 'HIP_THREAD_DEVICE_OK' in result.stdout


def test_rocm_fp64_cumsum_preserves_full_53bit_precision():
    # On gfx928 (hasDoubles == 0), native FP64 lowering to FP32 loses 1e-10
    # added to 1.0. Verify both public jt.cumsum and direct rocprim_cumsum
    # preserve full 53-bit binary64 mantissa in forward and reverse scans.
    vec = np.array([1.0, 1e-10, -1.0], dtype=np.float64)
    pair = np.array([[1.0, 1e-10], [1e-10, 1.0]], dtype=np.float64)
    with jt.no_grad():
        x = jt.array64(vec)
        out = jt.cumsum(x, dim=0)
        out.sync()
        assert out.location() == 'device' and str(out.dtype) == 'float64'
        got = out.numpy()
        assert (int(got.view(np.uint64)[1]) & ((1 << 29) - 1)) != 0
        np.testing.assert_allclose(got - np.array([1.0, 1.0, 0.0]),
                                   np.array([0.0, 1e-10, 1e-10]), rtol=1e-6, atol=0.0)

        p = jt.array64(pair)
        fwd = get_library_ops('rocprim').rocprim_cumsum(p, False)
        rev = get_library_ops('rocprim').rocprim_cumsum(p, True)
        jt.sync([fwd, rev])
        assert fwd.location() == rev.location() == 'device'
        assert (fwd.numpy()[0, 1] - 1.0) == pytest.approx(1e-10, rel=1e-6)
        assert (rev.numpy()[1, 0] - 1.0) == pytest.approx(1e-10, rel=1e-6)


def test_rocm_fp64_random_low_mantissa_bits_and_hiprand_state_checkpoint():
    jt.set_seed(2026)
    for kind in ('uniform', 'normal'):
        samples = jt.random((4096,), dtype='float64', type=kind)
        samples.sync()
        assert samples.location() == 'device' and str(samples.dtype) == 'float64'
        bits = samples.numpy().view(np.uint64)
        low29 = bits & ((1 << 29) - 1)
        assert int(np.count_nonzero(low29)) > 4000

    hiprand = jt.compile_extern.get_library('hiprand', load=True)
    assert hiprand is not None
    hiprand.curand_restore_state(0, 777777, 0)
    assert int(hiprand.curand_generator_seed(0)) == 777777
    assert int(hiprand.curand_generator_seed(-1)) == 777777
    assert int(hiprand.curand_generator_offset(0)) == 0
    assert int(hiprand.curand_generator_offset(-1)) == 0

    first = jt.rand((7,))
    first.sync()
    mid_seed = int(hiprand.curand_generator_seed(-1))
    mid_offset = int(hiprand.curand_generator_offset(-1))
    assert mid_offset == 7
    second = jt.rand((9,)).numpy().copy()
    hiprand.curand_restore_state(-1, mid_seed, mid_offset)
    replayed = jt.rand((9,)).numpy().copy()
    np.testing.assert_array_equal(second, replayed)

    span = list(hiprand.curand_reserve_philox(5))
    assert span == [mid_seed, mid_offset + 9]
    assert int(hiprand.curand_generator_offset(0)) == mid_offset + 9 + 8

    # Verify jt.autograd.checkpoint(..., preserve_rng_state=True) replays the
    # exact forward hiprand draw during backward and restores outside RNG state.
    hiprand.curand_restore_state(0, 314159, 0)
    recorded_masks = []

    def fn(inp):
        mask = (jt.rand(inp.shape) > 0.5).float32()
        recorded_masks.append(mask.detach().numpy().copy())
        return inp * mask

    x = jt.ones((64,), dtype='float32')
    x.start_grad()
    y = jt.autograd.checkpoint(fn, x, preserve_rng_state=True)
    outside_draw = jt.rand((11,))
    outside_draw.sync()
    expected_offset = int(hiprand.curand_generator_offset(0))
    dx = jt.grad(y.sum(), x)
    dx.sync()
    assert len(recorded_masks) == 2
    np.testing.assert_array_equal(recorded_masks[0], recorded_masks[1])
    np.testing.assert_array_equal(dx.numpy(), recorded_masks[0])
    assert int(hiprand.curand_generator_offset(0)) == expected_offset


def test_rocm_argsort_custom_input_indices_and_nccl_test_op_compile(tmp_path):
    import os
    import subprocess

    rocprim_ops = get_library_ops('rocprim')
    for width in (8, 2051):
        raw = np.linspace(width, 1, width, dtype=np.float32).reshape(1, width)
        custom_idx = (np.arange(width, dtype=np.int32) + 10000).reshape(1, width)
        offsets = np.array([0, width], dtype=np.int32)
        indices, values = rocprim_ops.rocprim_argsort(
            jt.array(raw), jt.array(custom_idx), jt.array(offsets), False, 'int32', True)
        jt.sync([indices, values])
        assert indices.location() == values.location() == 'device'
        np.testing.assert_array_equal(indices.numpy(), custom_idx[:, ::-1])
        np.testing.assert_array_equal(values.numpy(), raw[:, ::-1])

    root = jt.compiler.jittor_path
    repo_root = os.path.abspath(os.path.join(root, '..', '..'))
    nccl_test_cc = os.path.join(repo_root, 'backends', 'comm', 'nccl', 'ops', 'nccl_test_op.cc')
    rocm_home = os.environ.get('ROCM_HOME', '/opt/dtk')
    wrapper_cc = tmp_path / 'nccl_test_jit_check.cu'
    wrapper_cc.write_text(
        '#define JIT 1\n'
        '#define JIT_cuda 1\n'
        '#include "core/var.h"\n'
        '#include "nccl_test_op.h"\n'
        '#include "utils/str_utils.h"\n'
        '#include "nccl_wrapper.h"\n'
        'namespace jittor { using T = float; }\n'
        f'#include "{nccl_test_cc}"\n'
    )
    cmd = [
        jt.compiler.hipcc_path,
        '-std=c++17',
        '-fsyntax-only',
        '-DIS_ROCM=1',
        '-DHAS_ACCELERATOR=1',
        '-DJT_NCCL_NO_MPI=1',
        f'-I{os.path.join(repo_root, "src")}',
        f'-I{os.path.join(repo_root, "backends", "comm", "nccl", "inc")}',
        f'-I{os.path.join(repo_root, "backends", "comm", "nccl", "ops")}',
        f'-I{os.path.join(rocm_home, "include")}',
        f'-I{os.path.join(rocm_home, "include", "rccl")}',
        str(wrapper_cc),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr


def test_rocm_review_regressions_edge_cases():
    rocprim_ops = get_library_ops('rocprim')

    # 1. Segmented rocm_arg_reduce VJP with non-zero/empty/uneven offsets & strided input
    x = jt.array(np.array([[0.0, 1.0, 9.0], [2.0, 3.0, 4.0], [8.0, 5.0, 0.0]], dtype=np.float32))
    offsets = jt.array(np.array([1, 1, 3, 8], dtype=np.int32))
    idx, val = rocprim_ops.rocm_arg_reduce(x, offsets, 'maximum', False)
    dout = jt.array(np.array([10.0, 2.5, -3.0], dtype=np.float32))
    dx = jt.grad((val * dout).sum(), x)
    jt.sync([idx, val, dx])
    np.testing.assert_array_equal(idx.numpy(), np.array([-1, 1, 3], dtype=np.int32))
    np.testing.assert_allclose(
        dx.numpy(),
        np.array([[0.0, 0.0, 2.5], [0.0, 0.0, 0.0], [-3.0, 0.0, 0.0]], dtype=np.float32),
    )

    # Non-contiguous strided inputs to rocprim_argsort
    mat = jt.array(np.array([[4.0, 2.0, 3.0]], dtype=np.float32)).broadcast((2, 3))
    assert not mat._storage_is_contiguous()
    s_idx, s_val = rocprim_ops.rocprim_argsort(
        mat, jt.array(np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int32)),
        jt.array(np.array([0, 3, 6], dtype=np.int32)), False, 'int32', True)
    np.testing.assert_array_equal(s_val.numpy(), np.array([[2.0, 3.0, 4.0], [2.0, 3.0, 4.0]], dtype=np.float32))
    np.testing.assert_array_equal(s_idx.numpy(), np.array([[20, 30, 10], [50, 60, 40]], dtype=np.int32))

    # 2. Non-contiguous mask in jt.where
    mask_t = jt.array(np.array([[0, 1, 0]], dtype=np.int32)).broadcast((3, 3))
    assert not mask_t._storage_is_contiguous()
    r_idx, c_idx = jt.where(mask_t)
    np.testing.assert_array_equal(r_idx.numpy(), np.array([0, 1, 2]))
    np.testing.assert_array_equal(c_idx.numpy(), np.array([1, 1, 1]))

    # 3. Cumprod backward underflow (FP32) and intermediate overflow prevention (FP16)
    u = jt.array(np.array([1e-30, 1e-20], dtype=np.float32))
    du = jt.grad((jt.cumprod(u, dim=0) * jt.array(np.array([0.0, 1.0], dtype=np.float32))).sum(), u)
    np.testing.assert_allclose(du.numpy(), np.array([1e-20, 1e-30], dtype=np.float32), rtol=1e-5)

    h = jt.array(np.array([256.0, 1.0], dtype=np.float16))
    dh = jt.grad((jt.cumprod(h, dim=0) * jt.array(np.array([256.0, 0.0], dtype=np.float16))).sum(), h)
    np.testing.assert_allclose(dh.numpy().astype(np.float32), np.array([256.0, 0.0], dtype=np.float32))

    # 4. Hardswish large finite positive input (2**126) without value*6 overflow
    with jt.no_grad():
        big = jt.array(np.array([np.float32(2.0 ** 126), np.float32(-4.0)], dtype=np.float32))
        hs = jt.nn.hardswish(big)
        np.testing.assert_array_equal(hs.numpy(), np.array([np.float32(2.0 ** 126), np.float32(0.0)], dtype=np.float32))

    # 5. Unmasked single-query attention overflow (-Inf scores -> NaN, not 0)
    with jt.no_grad():
        q_inf = jt.full((1, 1, 1, 64), -1e30, dtype='float32')
        k_inf = jt.full((1, 1, 256, 64), 1e30, dtype='float32')
        v_one = jt.ones((1, 1, 256, 64), dtype='float32')
        out_sq = jt.nn.scaled_dot_product_attention(q_inf, k_inf, v_one)
        assert np.isnan(out_sq.numpy()).all()

    # 6. Rotary fusion explicit middle-axis broadcast equivalence
    with jt.no_grad():
        rx = jt.randn((128, 128, 8), dtype='float16')
        rcos_tbl = jt.randn((128, 8), dtype='float16')
        rsin_tbl = jt.randn((128, 8), dtype='float16')
        rcos_mat = rcos_tbl.broadcast((128, 128, 8), dims=[1]).clone()
        rsin_mat = rsin_tbl.broadcast((128, 128, 8), dims=[1]).clone()
        jt.sync([rx, rcos_tbl, rsin_tbl, rcos_mat, rsin_mat])

        def _rot(t):
            return jt.concat([-t[..., 4:], t[..., :4]], dim=-1)

        fused_cand = rx * rcos_tbl.broadcast((128, 128, 8), dims=[1]) + _rot(rx) * rsin_tbl.broadcast((128, 128, 8), dims=[1])
        ref_out = rx * rcos_mat + _rot(rx) * rsin_mat
        np.testing.assert_allclose(fused_cand.numpy().astype(np.float32), ref_out.numpy().astype(np.float32), atol=1e-2, rtol=1e-2)
