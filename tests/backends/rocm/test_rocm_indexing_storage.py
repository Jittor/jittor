"""ROCm indexing, bounds, indexed storage writes, write-back, row gather, concat/stack, and rocPRIM argsort tests."""

import pytest
import jittor as jt

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm, reason='ROCm required')


# ========================================================================
# test_rocm_index_bounds.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from _helpers.child_process import run_child_script



@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
@pytest.mark.parametrize('shape,axes', [
    ((3, 127, 5, 80), (0, 2, 1, 3)),
    ((2, 7, 9, 11, 5, 40), (0, 1, 3, 2, 4, 5)),
    ((2, 5, 257, 64), (0, 2, 1, 3)),
])
def test_materialized_dense_suffix_permutation(shape, axes, dtype):
    raw = (np.arange(np.prod(shape), dtype=np.int32) % 127 - 63).astype(np.float32).reshape(shape)
    raw.flat[:4] = [0., -0., np.inf, np.nan]
    with jt.no_grad():
        x = jt.array(raw).cast(dtype).sync()
        view = x._storage_permute(axes)
        assert not view._storage_is_contiguous()
        out = view.contiguous().sync()
        assert out.location() == 'device' and out._storage_is_contiguous()
        actual = out.float32().numpy()
        expected = raw.transpose(axes)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual[expected == 0]), np.signbit(expected[expected == 0]))


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16', 'int64', 'uint8'])
@pytest.mark.parametrize('layout', ['aligned', 'offset', 'strided', 'reversed'])
def test_materialized_getitem_preserves_bytes(dtype, layout):
    shape = (9, 11, 23, 128)
    pad = 1 if layout == 'offset' else 0
    raw = np.arange(np.prod(shape) + pad, dtype=np.int64)
    if dtype == 'int64':
        raw += 1 << 54
    elif dtype != 'uint8':
        raw = (raw % 113).astype('float32') / 8
        raw[pad:pad+4] = [0., -0., np.inf, np.nan]
    with jt.no_grad(), jt.flag_scope(backend_fallback='error'):
        x = jt.array(raw, dtype=dtype)[pad:].reshape(shape).sync()
        host = x.numpy()
        ids = np.array([0, -1, 4, 2, 1, 7], dtype=np.int64)
        index = jt.array(ids)
        if layout == 'strided':
            y = x[:, index, 1::2, ::2]
            expected = host[:, ids, 1::2, ::2]
        elif layout == 'reversed':
            y = x[:, ::-1, :, :]
            expected = host[:, ::-1, :, :]
        else:
            y = x[:, index, :, :]
            expected = host[:, ids, :, :]
        assert y.sync().location() == 'device'
        np.testing.assert_array_equal(y.numpy().view('uint8'), np.ascontiguousarray(expected).view('uint8'))


def test_materialized_getitem_graph_reads_live_indices():
    raw = np.arange(9*31*128, dtype=np.float32).reshape(9, 31, 128)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        step = jt.capture_step(lambda x, ids: x[:, ids, :], record=True)
        try:
            for i in range(7):
                ids = (np.arange(23, dtype=np.int64) + i) % 31 - 16
                y = step(jt.array(raw + i), jt.array(ids))
                assert y.sync().location() == 'device'
                np.testing.assert_array_equal(y.numpy(), (raw + i)[:, ids, :])
            assert step.refused is None and step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


@pytest.mark.parametrize('shape', [(1, 1536, 64), (3, 257, 7), (1, 65, 3)])
@pytest.mark.parametrize('dtype', ['float32', 'float16', 'int64'])
def test_skinny_slice_assignment(shape, dtype):
    raw = np.arange(np.prod(shape), dtype=np.int64).reshape(shape) % 127
    values = (np.arange(shape[1]) % 23).reshape(1, shape[1], 1)
    expected = raw.copy()
    expected[:, :, -2:-1] = values
    with jt.no_grad():
        x = jt.array(raw).cast(dtype).sync()
        y = jt.array(values).cast(dtype).sync()
        x[:, :, -2:-1] = y
        assert x.sync().location() == 'device'
        np.testing.assert_array_equal(x.numpy(), expected)


@pytest.mark.parametrize('dtype', ['int32', 'int64'])
def test_fused_runtime_floor_remainder(dtype):
    limits = np.iinfo(dtype)
    raw = np.resize(np.array([limits.min, limits.max, -17, -1, 0, 1, 17], dtype), 2051)
    with jt.no_grad(), jt.flag_scope(backend_fallback='error'):
        x = jt.array(raw, dtype=dtype).sync()
        for divisor in (1, 16, 7, -16, -7, -1, limits.min):
            y = (x % jt.array([divisor], dtype=dtype)) + 1
            assert y.sync(True).location() == 'device'
            np.testing.assert_array_equal(y.numpy(), raw % divisor + 1)


@pytest.mark.parametrize('dtype', ['int32', 'int64'])
def test_fused_checked_rows_share_table_metadata_on_replay(dtype):
    raw = np.arange(37 * 7, dtype=np.float32).reshape(37, 7)
    ids = (np.arange(2053, dtype=dtype) * 11) % 37 - 18
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        table = jt.array(raw).sync()

        def workload(x):
            return table[x] * 2 + table[x + 1]

        step = jt.capture_step(workload, record=False)
        try:
            for shift in range(6):
                live = ids + shift
                output = step(jt.array(live, dtype=dtype).sync())
                assert output.sync(True).location() == 'device'
                np.testing.assert_array_equal(output.numpy(), raw[live] * 2 + raw[live + 1])
            assert step.refused is None and step.stats['replayed'] > 0
        finally:
            step.invalidate()


def test_native_gather_scatter_keep_legal_negative_and_duplicate_indices():
    data = np.arange(20, dtype=np.float32).reshape(5, 4)
    ids = np.array([[0, -1, 0, -5], [2, 2, -1, 0], [-3, 0, 4, -2]], dtype=np.int64)
    x = jt.array(data)
    index = jt.array(ids)
    gathered = jt.gather(x, 0, index)
    expected = np.take_along_axis(data, ids, axis=0)
    assert gathered.sync(True).location() == 'device'
    np.testing.assert_array_equal(gathered.numpy(), expected)
    accum = jt.zeros_like(x).scatter_add(0, index, gathered)
    ref = np.zeros_like(data)
    np.add.at(ref, (ids, np.arange(data.shape[1])), expected)
    assert accum.sync(True).location() == 'device'
    np.testing.assert_array_equal(accum.numpy(), ref)


@pytest.mark.parametrize('shape', [(64, 4096), (3, 2051), (1, 2048)])
@pytest.mark.parametrize('index_dtype', ['int32', 'int64'])
def test_wide_row_gather_scatter(shape, index_dtype):
    rng = np.random.default_rng(513)
    raw = rng.integers(-8, 9, size=shape).astype(np.float32)
    ids = rng.integers(-shape[1], shape[1], size=shape).astype(index_dtype)
    with jt.no_grad(), jt.flag_scope(backend_fallback='error'):
        x = jt.array(raw).sync()
        index = jt.array(ids).sync()
        gathered = x.gather(-1, index)
        expected = np.take_along_axis(raw, ids, axis=1)
        assert gathered.sync(True).location() == 'device'
        np.testing.assert_array_equal(gathered.numpy(), expected)
        # Nonzero base and duplicate destinations exercise the reducing
        # write rather than a plain assignment or an overwrite of the base.
        accum = jt.ones_like(x)
        accum.scatter_add_(-1, index, gathered)
        ref = np.ones_like(raw)
        np.add.at(ref, (np.arange(shape[0])[:, None], ids), expected)
        assert accum.sync(True).location() == 'device'
        np.testing.assert_array_equal(accum.numpy(), ref)


@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16'])
def test_index_add_and_gather_backward_with_repeated_negative_indices(dtype):
    raw = (np.arange(35, dtype=np.float32).reshape(7, 5) % 9) - 4
    seeds = np.arange(15, dtype=np.float32).reshape(3, 5) - 7
    ids = np.array([2, -5, -1], dtype=np.int64)
    x = jt.array(raw, dtype=dtype).start_grad()
    src = jt.array(seeds, dtype=dtype).start_grad()
    index = jt.array(ids)
    out = jt.index_add(x, 0, index, src, alpha=2)
    # Gather each destination once per occurrence in the original index.
    gathered = jt.gather(out, 0, index.reshape((-1, 1)).broadcast(src.shape))
    dx, ds = jt.grad(gathered.sum(), [x, src])
    expected = raw.copy()
    np.add.at(expected, ids, 2 * seeds)
    counts = np.zeros_like(raw)
    np.add.at(counts, ids, 1)
    for result, reference in ((out, expected), (gathered, expected[ids]),
                              (dx, counts), (ds, 2 * counts[ids])):
        assert result.sync(True).location() == 'device'
        np.testing.assert_array_equal(result.float32().numpy(), reference)


@pytest.mark.parametrize('count', [0, 255, 4095, 4096, 65539])
@pytest.mark.parametrize('dtype', ['int32', 'int64'])
def test_where_rank_one_compacts_in_order(count, dtype):
    rng = np.random.default_rng(16)
    # Strided and offset predicate storage, with a partial final block.
    raw = rng.integers(-2, 3, 2 * count + 1, dtype=np.int32)
    x = jt.array(raw, dtype='int32').sync()[1::2]
    ids, = jt.where(x, dtype=dtype)
    assert ids.sync(True).location() == 'device'
    assert str(ids.dtype) == dtype
    np.testing.assert_array_equal(ids.numpy(), np.flatnonzero(raw[1::2]))


@pytest.mark.parametrize('op,bad', [
    ('getitem', 5), ('getitem', -6), ('gather', 5), ('gather', -6),
    ('scatter_add', 5), ('scatter_add', -6),
    ('index_add', (1 << 32) + 1), ('index_add', -(1 << 32) + 1),
])
def test_generic_index_kernels_refuse_invalid_rows(op, bad):
    # HIP traps invalidate a queue/context; isolate each call in a fresh child.
    # A fully materialized input avoids constant-folding an invalid selection.
    script = f'''
import numpy as np
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
jt.flags.use_cuda = 1
x = jt.array(np.arange(20, dtype=np.float32).reshape(5, 4))
x.sync(True)
raw = np.array([0, {bad}, -1], dtype=np.int64)
ids = jt.array(raw if {op!r} in ('getitem', 'index_add') else np.tile(raw[:, None], (1, 4)),
               dtype='int64')
ids.sync(True)
print('READY', x.location(), ids.location(), flush=True)
with forbid_backend_fallbacks():
    try:
        if {op!r} == 'getitem':
            result = x[ids]
        elif {op!r} == 'gather':
            result = jt.gather(x, 0, ids)
        elif {op!r} == 'index_add':
            result = jt.index_add(x, 0, ids, jt.ones((3, 4)))
        else:
            result = jt.scatter_add(x, 0, ids, jt.ones((3, 4)))
        result.sync(True)
        result.numpy()
    except Exception as exc:
        text = str(exc).lower()
        print('REFUSED', text, flush=True)
        raise SystemExit(0 if 'bounds' in text or 'trap' in text or 'device-side' in text or 'launch' in text else 2)
print('RETURNED', flush=True)
raise SystemExit(3)
'''
    result = run_child_script(script, text=True, timeout=1500, crash_isolated=True,
                              name='rocm_generic_index_bounds')
    text = (result.stdout or '') + (result.stderr or '')
    assert 'READY device device' in text and 'RETURNED' not in text, text
    if result.returncode != 0:
        # crash_isolated uses a shell: a SIGABRT/SIGSEGV/SIGILL becomes
        # 128 + signal, rather than subprocess's negative signal number.
        assert result.returncode in (134, 139, 132, -6, -11, -4) and any(
            s in text.lower() for s in (
                'out of bounds', 'hsa_status_error_exception', 'kernel vmfault', 'trap')), text


# ========================================================================
# test_rocm_indexed_storage_write.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm



@pytest.mark.parametrize('axis,dtype,index_dtype', [
    (0, 'float16', 'int64'), (1, 'float32', 'int32'), (2, 'bfloat16', 'int64')])
@pytest.mark.parametrize('captured', [False, True])
def test_live_native_single_axis_store(axis, dtype, index_dtype, captured):
    shape=(3,5,7)
    value_shape=shape[:axis]+(1,)+shape[axis+1:]
    expected=np.zeros(shape,dtype=np.float32)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        x=jt.zeros(shape,dtype=dtype)
        x.sync()
        assert x.location()=='device'
        before=x._mem_ptr_now
        seen=[]

        def write(value,index):
            assert x._try_indexed_storage_write(value,[index],[axis])
            return x+2

        step=jt.capture_step(write,record=False) if captured else write
        try:
            for i in range(7):
                old=x+4
                seen.append((old,expected.copy()+4))
                idx=(i%shape[axis])-shape[axis] if i%2 else i%shape[axis]
                val=jt.full(value_shape,i+1,dtype=dtype)
                result=step(val,jt.array(np.array([idx],dtype=index_dtype)))
                result.sync(True,False)
                assert result.location()=='device'
                slot=[slice(None)]*len(shape);slot[axis]=idx
                expected[tuple(slot)]=i+1
                np.testing.assert_array_equal(result.float32().numpy(),expected+2)
                assert x._mem_ptr_now==before
            for result, ref in seen:
                np.testing.assert_array_equal(result.float32().numpy(),ref)
            if captured: assert step.stats['replayed']>=2 and step.refused is None
        finally:
            if captured: step.invalidate()


@pytest.mark.parametrize('bad', [5, -6])
def test_invalid_single_axis_store_traps_in_isolated_context(bad):
    from _helpers.child_process import run_child_script
    import textwrap
    result = run_child_script(textwrap.dedent(f"""
        import jittor as jt
        from jittor._runtime import forbid_backend_fallbacks
        with jt.no_grad(), jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
            x=jt.zeros((2,5,7)); src=jt.ones((2,1,7)); idx=jt.array([{bad}]).int64()
            jt.sync_all(True)
            print('READY-FOR-HIP-INDEXED-STORE', flush=True)
            assert x._try_indexed_storage_write(src,[idx],[1])
            print('STORE-ACCEPTED', flush=True)
            jt.sync_all(True)
            print('INVALID-WRITE-COMPLETED', flush=True)
    """), env={'JT_SYNC':'0'}, text=True, timeout=180,
        crash_isolated=True, without_torch_mode=True, name='hip_invalid_indexed_store')
    output=result.stdout+result.stderr
    assert 'READY-FOR-HIP-INDEXED-STORE' in output, output
    assert result.returncode != 0 and 'INVALID-WRITE-COMPLETED' not in output, output
    assert 'HSA_STATUS_ERROR_EXCEPTION' in output or 'out of bounds' in output, output
    # The driver's fault is process/queue-local; valid work on this context
    # remains usable after the isolated child has exited.
    np.testing.assert_array_equal(jt.ones((3,)).numpy(), np.ones(3))


# ========================================================================
# test_rocm_write_back.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm



@pytest.mark.parametrize('count', [2, 129])
def test_write_back_multiple_dense_buffers(count):
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        # Odd byte counts exercise the scalar tail copy; a larger entry
        # count exercises the multiple-launch path of the bounded payload.
        before = [np.arange(17 + i % 5, dtype=np.int8 if i % 2 else np.float32)
                  for i in range(count)]
        targets = [jt.array(a) for a in before]
        jt.sync(targets)
        snapshot = targets[0] + 5
        values = [(target + 3).cast(target.dtype) for target in targets]
        written = jt.write_back(targets, values)
        jt.sync(written)
        assert len(written) == count
        for target, result, original in zip(targets, written, before):
            assert result.location() == 'device'
            assert jt.core.dispatch_context([result])[0] == 'rocm'
            np.testing.assert_array_equal(result.numpy(), original + 3)
            np.testing.assert_array_equal(target.numpy(), original + 3)
        # The preexisting reader must not observe the subsequent in-place
        # update. WriteBack's host API fix must preserve this dependency.
        np.testing.assert_array_equal(snapshot.numpy(), before[0] + 5)


# ========================================================================
# test_rocm_row_gather.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from _helpers.child_process import run_child_script



@pytest.mark.parametrize('dtype,shape,index_dtype', [
    ('float32', (31, 128), 'int64'),
    ('float32', (31, 33, 4), 'int32'),
    ('float16', (31, 256), 'int32'),
    ('bfloat16', (31, 8, 32), 'int64'),
    ('int64', (31, 64), 'int64'),
    ('uint8', (31, 512), 'int32'),
])
def test_aligned_rows_preserve_every_element(dtype, shape, index_dtype):
    rng = np.random.default_rng(31)
    indices = rng.integers(-shape[0], shape[0], size=4103).astype(index_dtype)
    if dtype == 'int64':
        data = np.int64(1 << 52) + np.arange(np.prod(shape), dtype='int64').reshape(shape)
    elif dtype == 'uint8':
        data = rng.integers(0, 256, size=shape, dtype=np.uint8)
    else:
        data = rng.integers(-32, 32, size=shape).astype('float32') / 8
        data.flat[:3] = [float('inf'), float('-inf'), float('nan')]
    x = jt.array(data, dtype=dtype)
    index = jt.array(indices)
    out = x.index_select(0, index)
    assert out.sync(True).location() == 'device'
    np.testing.assert_array_equal(out.numpy(), data[indices])


@pytest.mark.parametrize('dtype,width', [('float32', 2), ('float32', 4), ('int64', 1), ('int64', 2)])
@pytest.mark.parametrize('layout', ['dense', 'offset', 'stride', 'reverse'])
def test_short_packed_rows(dtype, width, layout):
    rng = np.random.default_rng(62)
    raw = np.arange(1 + 127 * width * 2, dtype=np.int64)
    if dtype == 'int64':
        raw += 1 << 54
    else:
        raw = raw.astype(np.float32)
        raw[2:6] = [0., -0., np.inf, np.nan]
    ids = rng.integers(-127, 127, (257, 131), dtype=np.int64)
    with jt.no_grad(), jt.flag_scope(backend_fallback='error', auto_graph_replay=0):
        start = int(layout == 'offset')
        x = jt.array(raw[start:start + 127 * width * 2], dtype=dtype).reshape((127, width * 2)).sync()
        if layout == 'stride':
            x = x[:, ::2]
        elif layout == 'reverse':
            x = x[:, :width][:, ::-1]
        else:
            x = jt.array(raw, dtype=dtype).sync()[start:start + 127 * width].reshape((127, width))
        expected = x.numpy()[ids]
        actual = x[jt.array(ids, dtype='int64').sync()].sync(True)
        assert str(actual.dtype) == dtype
        assert actual.location() == 'device'
        np.testing.assert_array_equal(actual.numpy().view('uint8'), expected.view('uint8'))


@pytest.mark.parametrize('width', [2, 4])
def test_short_packed_rows_graph(width):
    raw = np.arange(127 * width, dtype=np.float32).reshape(127, width)
    ids = np.arange(257 * 131, dtype=np.int64).reshape(257, 131) % 127 - 63
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0, backend_fallback='error'):
        step = jt.capture_step(lambda x, i: x[i], record=True)
        try:
            for shift in range(7):
                data = raw + shift
                index = ids + shift
                got = step(jt.array(data), jt.array(index, dtype='int64')).sync(True)
                assert got.location() == 'device'
                np.testing.assert_array_equal(got.numpy(), data[index])
            assert step.refused is None and step.stats['graph'] > 0, step._graph_refused
        finally:
            step.invalidate()


def test_short_packed_rows_gradient():
    ids = np.arange(33931, dtype=np.int64) % 127 - 63
    x = jt.array(np.arange(127 * 4, dtype=np.float32).reshape(127, 4)).start_grad().sync()
    gathered = x[jt.array(ids, dtype='int64').sync()].sync()
    grad = jt.grad(gathered.sum(), x).sync(True)
    expected = np.zeros((127, 4), dtype=np.float32)
    np.add.at(expected, ids, 1)
    assert grad.location() == 'device'
    np.testing.assert_array_equal(grad.numpy(), expected)


def test_float_payloads_are_copied_as_storage_bytes():
    rng = np.random.default_rng(5)
    data = rng.integers(0, 1 << 32, size=(17, 128), dtype=np.uint32).view(np.float32)
    data.flat[:4] = [0.0, -0.0, float('inf'), float('-inf')]
    x = jt.array(data)
    # Compare the bytes actually stored in the original Var, including NaNs.
    stored = x.numpy().view(np.uint32)
    ids = rng.integers(0, 17, size=4105, dtype=np.int64)
    copied = x[jt.array(ids)]
    assert copied.sync(True).location() == 'device'
    np.testing.assert_array_equal(copied.numpy().view(np.uint32), stored[ids])


@pytest.mark.parametrize('kind', ['odd', 'strided', 'strided_index', 'offset', 'middle', 'empty', 'short_index'])
def test_nonvectorized_layouts_and_axes(kind):
    rng = np.random.default_rng(77)
    data = rng.integers(-50, 50, size=(37, 129)).astype('float32')
    index = rng.integers(0, 37, size=4105, dtype=np.int32)
    x = jt.array(data)
    dim = 0
    if kind == 'strided':
        data = np.ascontiguousarray(data[:, :128].T)
        x = jt.array(data).transpose(0, 1)
        data = data.T
    elif kind == 'strided_index':
        data = np.ascontiguousarray(data[:, :128])
        x = jt.array(data)
    elif kind == 'offset':
        # Misaligned first pointer, despite a contiguous logical storage layout.
        backing = np.arange(1+37*128, dtype=np.float32)
        x = jt.array(backing)[1:].reshape((37, 128))
        data = backing[1:].reshape((37, 128))
    elif kind == 'middle':
        data = data.reshape(37, 3, 43)
        x = x.reshape(data.shape)
        dim = 1
        index = index % data.shape[dim]
    elif kind == 'empty':
        index = index[:0]
    elif kind == 'short_index':
        index = index[:17]
    ids = jt.array(np.repeat(index, 2))[::2] if kind == 'strided_index' else jt.array(index)
    result = x.index_select(dim, ids)
    np.testing.assert_array_equal(result.numpy(), np.take(data, index, axis=dim))


def test_duplicate_and_negative_row_gradients_and_scatter_gather():
    rng = np.random.default_rng(103)
    source = rng.integers(-4, 5, size=(37, 128)).astype('float32')
    index = rng.integers(-37, 37, size=4097, dtype=np.int64)
    weight = rng.integers(-2, 3, size=(len(index), 128)).astype('float32')
    x = jt.array(source)
    loss = (x[jt.array(index)] * jt.array(weight)).sum()
    grad = jt.grad(loss, x)
    expected = np.zeros_like(source)
    np.add.at(expected, index, weight)
    assert grad.sync(True).location() == 'device'
    np.testing.assert_array_equal(grad.numpy(), expected)
    raw = rng.integers(0, source.shape[1], source.shape, dtype=np.int32)
    gathered = x.gather(1, jt.array(raw))
    scattered = jt.zeros_like(x).scatter_add(1, jt.array(raw), gathered)
    got = np.take_along_axis(source, raw, axis=1)
    expected = np.zeros_like(source)
    np.add.at(expected, (np.arange(source.shape[0])[:, None], raw), got)
    assert scattered.sync(True).location() == 'device'
    np.testing.assert_array_equal(scattered.numpy(), expected)


@pytest.mark.parametrize('bad', [37, -38])
def test_vectorized_row_bounds_are_refused(bad):
    # A device trap poisons the context, so isolate both faults in fresh children.
    script = f'''
import numpy as np
import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
jt.flags.use_cuda = 1
x = jt.array(np.arange(37*128, dtype=np.float32).reshape(37, 128))
x.sync(True)
ids = np.zeros(4103, dtype=np.int64)
ids[-2] = {bad}
index = jt.array(ids)
index.sync(True)
print('READY', x.location(), index.location(), flush=True)
with forbid_backend_fallbacks():
    try:
        result = x[index]
        result.sync(True)
        result.numpy()
    except Exception as e:
        text = str(e).lower()
        print('REFUSED', text, flush=True)
        raise SystemExit(0 if 'bounds' in text or 'trap' in text or 'device-side' in text or 'launch' in text else 2)
print('RETURNED', flush=True)
raise SystemExit(3)
'''
    result = run_child_script(script, text=True, timeout=1500, crash_isolated=True,
                              name='rocm_row_gather_bounds')
    text = (result.stdout or '') + (result.stderr or '')
    assert 'READY device device' in text and 'RETURNED' not in text, text
    if result.returncode != 0:
        # crash_isolated uses a shell: a SIGABRT/SIGSEGV/SIGILL becomes
        # 128 + signal, rather than subprocess's negative signal number.
        assert result.returncode in (134, 139, 132, -6, -11, -4) and any(
            s in text.lower() for s in (
                'out of bounds', 'hsa_status_error_exception', 'kernel vmfault', 'trap')), text


# ========================================================================
# test_rocm_checked_rows_capture.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm
from _helpers.child_process import run_child_script



@pytest.mark.parametrize('dtype,shape,index_dtype', [
    ('float32', (19, 2), 'int64'),
    ('float32', (31, 3, 2), 'int32'),
    ('float16', (57, 4), 'int64'),
    ('int32', (131, 1), 'int32'),
])
def test_short_rows_replay_preserves_copy_and_index_semantics(dtype, shape, index_dtype):
    rng = np.random.default_rng(74)
    data = rng.integers(-8, 9, size=shape).astype(dtype)
    if dtype != 'int32':
        data.flat[:5] = [0., -0., np.inf, -np.inf, np.nan]
    ids = rng.integers(-shape[0], shape[0], size=2053, dtype=index_dtype)
    with jt.flag_scope(use_cuda=1, backend_fallback='error', auto_graph_replay=0), jt.no_grad():
        x = jt.array(data, dtype=dtype)
        indices = jt.array(ids, dtype=index_dtype)
        x.sync(True)
        indices.sync(True)
        eager = x.index_select(0, indices)
        assert eager._producer_name() == 'getitem'
        producers = []
        def body(t, idx):
            gathered = t.index_select(0, idx)
            producers.append(gathered._producer_name())
            return gathered, gathered * 2 + t.index_select(0, idx)
        step = jt.capture_step(body, record=False)
        saved = []
        try:
            for offset in range(7):
                a = np.roll(data, offset, axis=0)
                b = np.roll(ids, offset)
                source = jt.array(a, dtype=dtype)
                index = jt.array(b, dtype=index_dtype)
                got, twice = step(source, index)
                got.sync(True)
                twice.sync(True)
                assert got.location() == twice.location() == 'device'
                expected = a[b]
                np.testing.assert_array_equal(got.numpy(), expected)
                np.testing.assert_array_equal(twice.numpy(), expected*2 + expected)
                if dtype != 'int32':
                    assert np.array_equal(np.signbit(got.numpy()[expected == 0]),
                                          np.signbit(expected[expected == 0]))
                source.assign(jt.zeros_like(source))
                saved.append((got, expected))
            assert 'reindex' in producers, producers
            assert step.stats['replayed'] >= 2
            for got, expected in saved:
                np.testing.assert_array_equal(got.numpy(), expected)
        finally:
            step.invalidate()


def test_checked_rows_retains_gradient_owner():
    with jt.flag_scope(use_cuda=1, backend_fallback='error', auto_graph_replay=0):
        x = jt.ones((37, 2), dtype='float32').start_grad()
        ids = np.arange(2053, dtype=np.int64) % 37
        gathered = x.index_select(0, jt.array(ids, dtype='int64'))
        assert gathered._producer_name() == 'getitem'
        result = jt.grad(gathered.sum(), x)
        expected = np.bincount(ids, minlength=37).astype(np.float32)
        result.sync(True)
        assert result.location() == 'device'
        np.testing.assert_array_equal(result.numpy(), np.repeat(expected[:, None], 2, axis=1))


@pytest.mark.parametrize('bad', [37, -38])
def test_checked_rows_replay_refuses_invalid_indices(bad):
    script = f'''
import jittor as jt
import numpy as np
jt.flags.use_cuda = 1
with jt.no_grad(), jt.flag_scope(backend_fallback='error', auto_graph_replay=0):
    source = jt.array(np.arange(74, dtype=np.float32).reshape(37, 2))
    normal = np.arange(2053, dtype=np.int64) % 37
    producers = []
    def body(x, ids):
        y = x.index_select(0, ids)
        producers.append(y._producer_name())
        return y * 3
    step = jt.capture_step(body, record=False)
    for _ in range(5):
        step(source, jt.array(normal, dtype='int64')).sync(True)
    assert 'reindex' in producers and step.stats['replayed'] >= 2, (producers, step.stats)
    print('READY captured checked row read', flush=True)
    normal[-2] = {bad}
    try:
        y = step(source, jt.array(normal, dtype='int64'))
        y.sync(True)
        y.numpy()
    except Exception as e:
        text = str(e).lower()
        print('REFUSED', text, flush=True)
        raise SystemExit(0 if 'bounds' in text or 'trap' in text or 'device-side' in text or 'launch' in text else 2)
print('RETURNED', flush=True)
raise SystemExit(3)
'''
    result = run_child_script(script, text=True, timeout=600, crash_isolated=True,
                              name='rocm_checked_rows_capture_bounds')
    text = (result.stdout or '') + (result.stderr or '')
    assert 'READY captured checked row read' in text and 'RETURNED' not in text, text
    if result.returncode != 0:
        assert result.returncode in (134, 139, 132, -6, -11, -4) and any(
            name in text.lower() for name in ('out of bounds', 'hsa_status_error_exception', 'kernel vmfault', 'trap')), text


# ========================================================================
# test_rocm_multi_join.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from _helpers.rocm import native_rocm
from jittor._runtime.dispatch import select_kernel, registered_kernel, override_kernel
from jittor.backends.rocm.kernels import concatenation



def _check_device(x):
    x.sync()
    assert x.location() == 'device'
    assert jt.core.dispatch_context([x])[0] == 'rocm'


@pytest.mark.parametrize('count,dim', [(2, 0), (8, 1), (8, -1), (32, 0)])
@pytest.mark.parametrize('dtype', ['float32', 'float16', 'bfloat16', 'int32'])
def test_concat_full_output_with_unequal_widths(count, dim, dtype):
    # Odd widths exercise the scalar path, while multiples of 4/8 on the
    # inner axis exercise 16-byte vector copies. Distinct values are needed:
    # a scalar mean cannot detect a wrong source order or wrong concatenation.
    axis = dim % 3
    with jt.no_grad():
        raw = []
        for i in range(count):
            shape = [2, 3, 8]
            shape[axis] = 1 + i % 3
            raw.append((np.arange(np.prod(shape), dtype=np.float32).reshape(shape) % 9) + i)
        xs = [jt.array(a).cast(dtype).contiguous() for a in raw]
        provider = registered_kernel('tensor.concat', 'rocm')
        assert provider is not None
        assert select_kernel('tensor.concat', xs, dim) is provider
        got = jt.concat(xs, dim)
        _check_device(got)
        assert got.dtype == xs[0].dtype and got.is_stop_grad()
        np.testing.assert_array_equal(got.float32().numpy(), np.concatenate(raw, axis=dim))


@pytest.mark.parametrize('count,dim', [(8, 0), (4, 1), (8, -1), (32, -2)])
def test_stack_full_output_large_input_lists(count, dim):
    with jt.no_grad():
        raw = [np.arange(2*3*8, dtype=np.float32).reshape(2, 3, 8) + 100*i for i in range(count)]
        xs = [jt.array(a).contiguous() for a in raw]
        direct = concatenation.stack(xs, dim)
        assert direct is not None
        actual = jt.stack(xs, dim)
        for out in (direct, actual):
            _check_device(out)
            assert out.is_stop_grad() and out._storage_is_contiguous()
            np.testing.assert_array_equal(out.numpy(), np.stack(raw, axis=dim))


def test_concat_provider_guard_and_registry_override():
    with jt.no_grad():
        x = jt.array(np.arange(24, dtype=np.float32).reshape(4, 6)).contiguous()
        # Explicitly noncontiguous, mixed dtype, empty and excessive input
        # count preserve the already-supported generic paths.
        view = x.transpose(1, 0)
        # Native Jittor may materialize a transpose instead of representing
        # it as a storage view. The Torch test below exercises genuine
        # noncontiguous view rejection; native verifies logical values either way.
        if not view._storage_is_contiguous():
            assert not concatenation.supported([view, view], 0)
        assert not concatenation.supported([x, x.int32()], 0)
        assert not concatenation.supported([jt.zeros((4, 0)), x], 1)
        assert not concatenation.supported([x] * 33, 0)
        assert not concatenation.supported([x, x], 3)
        if not view._storage_is_contiguous():
            assert concatenation.stack([view] * 8, 0) is None
        np.testing.assert_array_equal(jt.concat([view, view], 0).numpy(),
                                      np.concatenate([view.numpy()] * 2, 0))
        with jt.flag_scope(amp_reg=jt.amp_flags.prefer16):
            assert not concatenation.supported([x, x], 0)
        expected = np.concatenate([x.numpy()] * 8, 1)
        with override_kernel('tensor.concat', 'rocm', None):
            np.testing.assert_array_equal(jt.concat([x] * 8, 1).numpy(), expected)
        calls = []
        provider = registered_kernel('tensor.concat', 'rocm')
        def traced(*args, **kwargs):
            calls.append(True)
            return provider(*args, **kwargs)
        with override_kernel('tensor.concat', 'rocm', traced):
            np.testing.assert_array_equal(jt.concat([x]*8, 1).numpy(), expected)
        assert len(calls) == 1


def test_gradient_route_is_not_replaced():
    x = jt.array(np.arange(6, dtype=np.float32).reshape(2, 3)).start_grad()
    assert select_kernel('tensor.concat', [x] * 4, 1) is None
    assert concatenation.stack([x]*4, 0) is None
    for result in (jt.concat([x]*4, 1), jt.stack([x]*4, 0)):
        g = jt.grad((result * result).sum(), x)
        _check_device(g)
        np.testing.assert_array_equal(g.numpy(), 8*x.numpy())
        h = jt.grad(g.sum(), x)
        _check_device(h)
        np.testing.assert_array_equal(h.numpy(), np.full(x.shape, 8, np.float32))


@pytest.mark.parametrize('kind,dim', [('concat', 1), ('stack', 0)])
def test_native_capture_joins_changed_inputs(kind, dim):
    fn = getattr(jt, kind)
    oracle = np.concatenate if kind == 'concat' else np.stack
    def step(*inputs):
        return fn(inputs, dim)
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        runner = jt.capture_step(step, record=False)
        try:
            saved = []
            for i in range(5):
                raw = [np.full((2, 3, 8), i*10+j, dtype=np.float32) for j in range(8)]
                xs = [jt.array(a).contiguous() for a in raw]
                out = runner(*xs)
                expected = oracle(raw, axis=dim)
                # Rebind one holder while its former bytes may still be read.
                xs[0].assign(jt.full(xs[0].shape, -123.))
                _check_device(out)
                np.testing.assert_array_equal(out.numpy(), expected)
                saved.append((out, expected))
            assert runner.stats['replayed'] > 0
            for out, expected in saved:
                np.testing.assert_array_equal(out.numpy(), expected)
        finally:
            runner.invalidate()


@pytest.mark.parametrize('kind,axis', [('concat', 1), ('stack', -1)])
def test_full_join_mean_remains_lazy(kind, axis):
    rng = np.random.default_rng(5375)
    shapes = [(128, 67), (128, 69), (128, 71), (128, 73)]
    if kind == 'stack':
        shapes = [shapes[0]] * len(shapes)
    raw = [rng.normal(size=shape).astype(np.float32) for shape in shapes]
    merge = np.concatenate if kind == 'concat' else np.stack
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        xs = [jt.array(a) for a in raw]
        joined = getattr(jt, kind)(xs, axis)
        reduced = jt.mean(joined)
        assert reduced._producer_name() == 'code'
        assert tuple(reduced.shape) == () and reduced.dtype == joined.dtype
        assert not joined.is_finished
        assert [v.id for v in reduced._inputs()] == [v.id for v in joined._inputs()]
        _check_device(reduced)
        np.testing.assert_allclose(reduced.item(), merge(raw, axis=axis).mean(dtype=np.float64),
                                   atol=2e-8, rtol=2e-6)
        np.testing.assert_array_equal(joined.numpy(), merge(raw, axis=axis))
        assert concatenation.join_mean(joined, divisor=joined.numel()) is None


def test_full_join_mean_vector_tiles_and_tail():
    rng = np.random.default_rng(736)
    # Mix aligned full tiles with partial tiles from unequal input lengths.
    raw = [rng.normal(size=n).astype(np.float32) for n in (16384, 8195, 12289)]
    with jt.no_grad(), jt.flag_scope(backend_fallback='error', auto_graph_replay=0):
        xs = [jt.array(a).sync() for a in raw]
        joined = concatenation.concat(xs, 0)
        assert joined is not None
        reduced = concatenation.join_mean(joined, divisor=joined.numel())
        assert reduced is not None and not joined.is_finished
        _check_device(reduced)
        np.testing.assert_allclose(reduced.item(), np.concatenate(raw).mean(dtype=np.float64),
                                   rtol=2e-6, atol=2e-8)
        np.testing.assert_array_equal(joined.numpy(), np.concatenate(raw))


@pytest.mark.parametrize('pattern,expected', [('posinf', np.inf), ('neginf', -np.inf),
                                             ('opposite', np.nan), ('nan', np.nan)])
def test_full_join_mean_propagates_nonfinite(pattern, expected):
    raw = [np.ones((128, 128), dtype=np.float32) for _ in range(4)]
    if pattern in ('posinf', 'opposite'):
        raw[0][3, 9] = np.inf
    if pattern in ('neginf', 'opposite'):
        raw[-1][3, 9] = -np.inf
    if pattern == 'nan':
        raw[-1][3, 9] = np.nan
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        xs = [jt.array(a) for a in raw]
        joined = jt.concat(xs, 1)
        got = joined.mean()
        assert got._producer_name() == 'code'
        assert not joined.is_finished
        assert [v.id for v in got._inputs()] == [v.id for v in joined._inputs()]
        _check_device(got)
        np.testing.assert_equal(got.item(), expected)


def test_join_mean_dependency_and_assignment_decline():
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        a = jt.ones((128, 128))
        b = jt.full((128, 128), 4.0)
        joined = jt.concat([a, b], 1)
        joined._add_dependency([jt.full((1,), 3.0)])
        assert concatenation.join_mean(joined, divisor=joined.numel()) is None
        np.testing.assert_allclose(joined.mean().item(), 2.5)
        joined = jt.concat([a, b], 1)
        joined.assign(jt.full(joined.shape, 7.0))
        assert concatenation.join_mean(joined, divisor=joined.numel()) is None
        np.testing.assert_allclose(joined.mean().item(), 7.0)


@pytest.mark.parametrize('kind', ['concat', 'stack'])
def test_join_mean_counts_repeated_inputs(kind):
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0):
        a = jt.full((128, 128), -3.0)
        b = jt.full((128, 128), 11.0)
        merged = getattr(jt, kind)([a, a, b, a], 1)
        mean = merged.mean()
        assert mean._producer_name() == 'code'
        assert [v.id for v in mean._inputs()] == [v.id for v in merged._inputs()]
        _check_device(mean)
        np.testing.assert_equal(mean.item(), 0.5)


# ========================================================================
# test_rocm_stack.py
# ========================================================================

import numpy as np
import pytest

import jittor as jt
from jittor._runtime.dispatch import registered_kernel, select_kernel
from jittor.backends.cuda.kernels.misc.tensor_ops import _stack_no_grad_cuda_fast
from jittor.ops.shape_ops import _stack_cpu_source
from _helpers.rocm import native_rocm



def _assert_device(value):
    value.sync()
    assert value.location() == "device"
    assert jt.core.dispatch_context([value])[0] == "rocm"


@pytest.mark.parametrize("dtype,dim,count", [
    ("float32", 0, 2), ("float32", 1, 3), ("float32", -1, 2),
    ("float16", -1, 3), ("float16", 1, 2), ("bfloat16", 3, 2),
    ("int32", 0, 2), ("int64", -1, 3), ("bool", 1, 2),
])
def test_no_grad_stack_copy(dtype, dim, count):
    raw = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with jt.no_grad():
        xs = [jt.array(raw + i).cast(dtype) for i in range(count)]
        provider = registered_kernel("misc.stack_no_grad", "rocm")
        assert provider is _stack_no_grad_cuda_fast.__wrapped__
        assert select_kernel("misc.stack_no_grad", xs, dim, _stack_cpu_source) is provider
        direct = _stack_no_grad_cuda_fast(xs, dim, _stack_cpu_source)
        assert direct is not None
        actual = jt.stack(xs, dim)
        for result in (direct, actual):
            _assert_device(result)
            assert result.is_stop_grad() and result.dtype == xs[0].dtype
            want = np.stack([x.float32().numpy() for x in xs], axis=dim)
            np.testing.assert_array_equal(result.float32().numpy(), want)


@pytest.mark.parametrize("kind", ["stride1d", "transpose", "offset", "broadcast"])
def test_no_grad_stack_strided_inputs(kind):
    raw = np.arange(24, dtype=np.float32).reshape(4, 6)
    with jt.no_grad():
        base = jt.array(raw)
        if kind == "stride1d":
            a = base.reshape(-1)[1::2]
            b = base.reshape(-1)[::2]
        elif kind == "transpose":
            a = base.transpose(1, 0)
            b = a + 1
        elif kind == "offset":
            a, b = base[1:3], base[2:4]
        else:
            a, b = base[:1].broadcast((4, 6)), base[-1:].broadcast((4, 6))
        want = np.stack([a.numpy(), b.numpy()], axis=-1)
        out = _stack_no_grad_cuda_fast([a, b], -1, _stack_cpu_source)
        assert out is not None
        _assert_device(out)
        assert out._storage_is_contiguous()
        np.testing.assert_array_equal(out.numpy(), want)


def test_stack_grad_and_unsupported_shapes_use_composite():
    x = jt.array(np.arange(6, dtype=np.float32).reshape(2, 3)).start_grad()
    y = x * 2
    assert _stack_no_grad_cuda_fast([x, y], -1, _stack_cpu_source) is None
    result = jt.stack([x, y], -1)
    dx = jt.grad(result.sum(), x)
    _assert_device(dx)
    np.testing.assert_array_equal(dx.numpy(), np.full((2, 3), 3, dtype=np.float32))
    with jt.no_grad():
        assert _stack_no_grad_cuda_fast([x, x.int32()], -1, _stack_cpu_source) is None
        assert _stack_no_grad_cuda_fast([x] * 33, -1, _stack_cpu_source) is None
        assert _stack_no_grad_cuda_fast([x, x[:, :1]], -1, _stack_cpu_source) is None
        assert _stack_no_grad_cuda_fast([jt.zeros((2, 0))] * 2, 0, _stack_cpu_source) is None


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("layout", ["slice", "broadcast"])
def test_capture_strided_pair_stack_exact(dtype,layout):
    from jittor._runtime import step_capture
    rng = np.random.default_rng(527)
    shape = (3,5,17,9)
    observed = []
    def workload(first, packed):
        second = (packed[..., 1::2] if layout == 'slice'
                  else packed[:1].broadcast(shape))
        value = _stack_no_grad_cuda_fast([first, second], -1, _stack_cpu_source)
        if step_capture.active() or step_capture.tracing():
            observed.append(value._producer_name())
        return value
    with jt.no_grad(), jt.flag_scope(auto_graph_replay=0,amp_reg=0,backend_fallback='error'):
        runner = jt.capture_step(workload, record=False)
        try:
            for i in range(8):
                raw1 = rng.standard_normal(shape,dtype=np.float32)
                raw2 = rng.standard_normal(shape[:-1]+(18,) if layout=='slice' else (1,)+shape[1:],dtype=np.float32)
                raw1.reshape(-1)[:5] = [0.,-0.,np.nan,np.inf,-np.inf]
                raw2.reshape(-1)[:6] = [-0.,0.,np.nan,np.inf,-np.inf,1.]
                first = jt.array(raw1).cast(dtype).stop_grad()
                packed = jt.array(raw2).cast(dtype).stop_grad()
                a,b = first.float32().numpy(),packed.float32().numpy()
                expected=np.stack((a,b[...,1::2] if layout=='slice' else np.broadcast_to(b,shape)),axis=-1)
                actual=runner(first,packed)
                _assert_device(actual)
                assert actual.is_stop_grad() and actual.dtype==first.dtype
                got=actual.float32().numpy()
                np.testing.assert_array_equal(got,expected)
                zeros=expected==0
                np.testing.assert_array_equal(np.signbit(got[zeros]),np.signbit(expected[zeros]))
            assert runner.refused is None and runner.stats['replayed'] >= 4
            assert 'ternary' in observed
        finally:
            runner.invalidate()


# ========================================================================
# test_rocprim_argsort.py
# ========================================================================

import numpy as np
import pytest
import jittor as jt
from _helpers.rocm import native_rocm



@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32', 'float64', 'int32', 'int64'])
@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('width', [63, 193, 511, 1001, 1307, 2051])
@pytest.mark.parametrize('index_dtype', ['int32', 'int64'])
def test_rocprim_argsort_keys_and_indices(dtype, descending, width, index_dtype):
    _check_rocprim_argsort_keys_and_indices(dtype, descending, width, index_dtype, 3)


@pytest.mark.parametrize('dtype', ['float16', 'bfloat16', 'float32', 'int32'])
@pytest.mark.parametrize('descending', [False, True])
@pytest.mark.parametrize('width', [7, 13, 29])
@pytest.mark.parametrize('index_dtype', ['int32', 'int64'])
def test_rocprim_wave_sort_keys_and_indices(dtype, descending, width, index_dtype):
    _check_rocprim_argsort_keys_and_indices(dtype, descending, width, index_dtype, 1031)


def _check_rocprim_argsort_keys_and_indices(dtype, descending, width, index_dtype, rows):
    raw = np.random.default_rng(112).integers(-20, 21, size=(rows, width)).astype(
        'float32' if dtype == 'bfloat16' else dtype)
    if dtype.startswith('int'):
        limits = np.iinfo(dtype)
        raw[:, :3] = [limits.min, limits.max, limits.max - 1]
    else:
        raw[:, :5] = [0.0, -0.0, np.inf, -np.inf, np.nan]
        raw[:, 6] = -np.nan
    x = jt.array(raw, dtype=dtype)
    order, result = jt.argsort(x, dim=-1, descending=descending, dtype=index_dtype, stable=True)
    for tensor in (order, result):
        tensor.sync()
        assert tensor.location() == 'device'
    assert str(order.dtype) == index_dtype
    assert str(result.dtype) == dtype
    if dtype == 'bfloat16':
        raw = x.float32().numpy()
    if raw.dtype.kind == 'i':
        keys = ~raw if descending else raw
    elif descending:
        # Torch orders NaN above finite values. A separate group preserves all
        # NaN positions in the original order, including negative NaN payloads.
        keys = np.where(np.isnan(raw), -np.inf, -raw)
        expected = np.lexsort((keys, ~np.isnan(raw)), axis=-1)
    else:
        keys = raw
    if not (descending and raw.dtype.kind == 'f'):
        expected = np.argsort(keys, axis=-1, kind='stable')
    np.testing.assert_array_equal(order.numpy(), expected)
    actual = (result.float32() if dtype == 'bfloat16' else result).numpy()
    wanted = np.take_along_axis(raw, expected, axis=-1)
    np.testing.assert_array_equal(actual, wanted)
    if raw.dtype.kind == 'f':
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(wanted))


def test_rocprim_argsort_outer_axis_value_gradient():
    data = np.array([[9., -1., 1.], [6., 3., 8.], [0., 1., 6.], [2., 5., 3.]], np.float32)
    weights = np.arange(data.size, dtype=np.float32).reshape(data.shape) + 0.25
    x = jt.array(data)
    indices, values = jt.argsort(x, dim=-2, descending=True, stable=True)
    grad = jt.grad((values * jt.array(weights)).sum(), x)
    for tensor in (indices, values, grad):
        tensor.sync()
        assert tensor.location() == 'device'
    order = np.argsort(-data, axis=0, kind='stable')
    expected = np.empty_like(data)
    np.put_along_axis(expected, order, weights, axis=0)
    np.testing.assert_array_equal(indices.numpy(), order)
    np.testing.assert_array_equal(grad.numpy(), expected)


@pytest.mark.parametrize('dim', [1, 3, 7, 8, 9])
@pytest.mark.parametrize('keys,offset', [(512, 0), (516, 1), (513, 0)])
def test_rocm_cdist_packed_keys_and_scalar_fallback(dim, keys, offset):
    from jittor.backends.rocm.kernels import distance
    rng = np.random.default_rng(53)
    # Odd query count and partial key tile; a dense offset view must not
    # be passed to the aligned vector load path.
    a = rng.standard_normal((2, 257, dim), dtype=np.float32)
    b = rng.standard_normal((2, keys, dim), dtype=np.float32)
    a[:, 0] = b[:, 0]
    a[0, 1, 0] = np.inf
    b[1, 2, 0] = np.nan
    with jt.no_grad(), jt.flag_scope(backend_fallback='error', auto_graph_replay=0):
        x = jt.array(a).sync()
        y = jt.array(np.concatenate((np.zeros(offset, np.float32), b.ravel()))).sync()
        y = y[offset:].reshape(b.shape)
        assert distance.supported(x, y)
        out = distance.cdist_l2(x, y)
        _check_device(out)
        expected = np.sqrt(np.sum((a[:, :, None, :] - b[:, None, :, :])**2, axis=-1))
        np.testing.assert_allclose(out.numpy(), expected, rtol=2e-6, atol=1e-6, equal_nan=True)


def test_hipfft_plan_cache_distinguishes_normalization():
    from jittor._runtime.backend_libraries import get_library_ops
    from jittor.backends.rocm.kernels import real_fft
    if get_library_ops('hipfft') is None:
        pytest.skip('hipFFT SDK not installed')
    rng = np.random.default_rng(982)
    with jt.no_grad(), jt.flag_scope(backend_fallback='error', auto_graph_replay=0):
        for norm in ('backward', 'ortho', 'forward', 'backward', 'forward', 'ortho'):
            raw = rng.standard_normal((5, 127), dtype=np.float32)
            x = jt.array(raw).sync()
            z = real_fft.rfft(x, norm=norm)
            _check_device(z)
            expected = np.fft.rfft(raw, norm=norm)
            original = z.numpy().copy()
            np.testing.assert_allclose(original, expected, rtol=3e-5, atol=3e-5)
            y = real_fft.irfft(z, n=127, norm=norm)
            _check_device(y)
            np.testing.assert_allclose(y.numpy(), raw, rtol=3e-5, atol=3e-5)
            np.testing.assert_array_equal(z.numpy(), original)


def test_rocprim_uniform_sort_handles_empty_batch_and_empty_axis():
    for shape, axis in (((0, 19), 1), ((2, 0), 1)):
        idx, value = jt.argsort(jt.empty(shape), dim=axis, stable=True)
        jt.sync([idx, value])
        assert tuple(idx.shape) == tuple(value.shape) == shape
