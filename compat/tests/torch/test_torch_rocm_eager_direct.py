"""Direct ROCm eager launches and their lazy escape hatches."""
import numpy as np
import pytest
import torch
import jittor as jt

from jittor._runtime.dispatch import override_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks

pytestmark = pytest.mark.skipif(not jt.compiler.has_rocm or not torch.cuda.is_available(),
                               reason="ROCm accelerator required")


def _ready(data, dtype):
    value = torch.tensor(data, dtype=dtype, device='cuda')
    value.sync(True)
    assert value.is_finished and value.location() == 'device'
    return value


def _numpy(value):
    return (value.float() if value.dtype == torch.bfloat16 else value).detach().cpu().numpy()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize('width', [29, 129, 1024, 4096])
def test_pointwise_and_rows(dtype, width):
    rng = np.random.default_rng(271)
    with torch.no_grad(), forbid_backend_fallbacks():
        x = _ready(rng.normal(size=(9, width)).astype('float32'), dtype)
        w = _ready(rng.normal(size=(width,)).astype('float32'), dtype)
        b = _ready(rng.normal(size=(width,)).astype('float32'), dtype)
        for direct, normal in (
            (lambda: jt.core._rocm_eager_gelu(x, True),
             lambda: torch.nn.functional.gelu(x, approximate='tanh')),
            (lambda: jt.core._rocm_eager_gelu(x, False),
             lambda: torch.nn.functional.gelu(x, approximate='none')),
            (lambda: jt.core._rocm_eager_softmax(x, -1, False),
             lambda: torch.nn.functional.softmax(x, dim=-1)),
            (lambda: jt.core._rocm_eager_layer_norm(x, (width,), w, b, 1e-5),
             lambda: torch.nn.functional.layer_norm(x, (width,), w, b)),
            (lambda: jt.core._rocm_eager_layer_norm(x, (9, width), None, None, 1e-5),
             lambda: torch.nn.functional.layer_norm(x, (9, width))),
        ):
            result = direct()
            if result is None and 9 * width > 4096:
                # Only the multi-axis normalization exceeds the bounded tile.
                continue
            assert result is not None and result.is_finished and result.location() == 'device'
            assert type(result) is torch.Tensor and result.dtype == dtype and not result.requires_grad
            with jt.flag_scope(keep_graph=1):
                reference = normal()
            rtol, atol = {torch.float32: (2e-5, 3e-6), torch.float16: (2e-3, 2e-5),
                          torch.bfloat16: (9e-3, 3e-4)}[dtype]
            np.testing.assert_allclose(_numpy(result), _numpy(reference), rtol=rtol, atol=atol)


def test_row_special_values_and_declines():
    with torch.no_grad(), forbid_backend_fallbacks():
        x = _ready([[-np.inf, -np.inf], [1, np.nan], [np.inf, 0]], torch.float32)
        softmax = jt.core._rocm_eager_softmax
        ys = _numpy(softmax(x, -1, True))
        np.testing.assert_array_equal(ys[0], 0)
        assert np.isnan(ys[1:]).all() and np.isnan(_numpy(softmax(x, -1, False))).all()
        assert softmax(x, 0, False) is None
        assert softmax(x.T, -1, False) is None
        assert softmax(x.cpu(), -1, False) is None
        assert softmax(x.to(torch.float64), -1, False) is None
        with jt.flag_scope(keep_graph=2):
            assert softmax(x, -1, False) is None
        with jt.flag_scope(amp_reg=1):
            assert softmax(x, -1, False) is None
        extreme = _ready([[3e38, -3e38, 3e38, -3e38]], torch.float32)
        y = jt.core._rocm_eager_layer_norm(extreme, (4,), None, None, 1e-5)
        np.testing.assert_allclose(_numpy(y), [[1, -1, 1, -1]])
    x.requires_grad_(True)
    assert jt.core._rocm_eager_gelu(x, True) is None
    assert softmax(x, -1, False) is None
    assert jt.core._rocm_eager_layer_norm(x, (2,), None, None, 1e-5) is None


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16,
                                   torch.int32, torch.int64])
@pytest.mark.parametrize('axis', [1, -1])
def test_ready_indexing(dtype, axis):
    dim = axis % 3
    raw = np.arange(2 * 7 * 9, dtype=np.int64).reshape(2, 7, 9) % 9
    if dtype == torch.int64:
        raw += 1 << 48
    index_shape = list(raw.shape)
    index_shape[dim] = 3
    ids = np.random.default_rng(32).integers(-raw.shape[dim], raw.shape[dim], index_shape)
    gathered = np.take_along_axis(raw, ids, axis=dim)
    coords = list(np.indices(index_shape))
    coords[dim] = ids
    expected = np.zeros_like(raw)
    np.add.at(expected, tuple(coords), gathered)
    # Every duplicate has the same source, so overwrite is unambiguous.
    overwrite = np.zeros_like(raw)
    overwrite[tuple(coords)] = gathered
    index_dtype = torch.int64 if axis == 1 else torch.int32
    with torch.no_grad(), forbid_backend_fallbacks():
        x, i = _ready(raw, dtype), _ready(ids, index_dtype)
        g = torch.gather(x, axis, i)
        assert g.is_finished and g.location() == 'device'
        np.testing.assert_array_equal(_numpy(g), gathered)
        z = _ready(np.zeros_like(raw), dtype)
        version = z._version
        assert z.scatter_add_(axis, i, g) is z
        assert z.is_finished and z.location() == 'device' and z._version == version + 1
        np.testing.assert_array_equal(_numpy(z), expected)
        new = _ready(np.zeros_like(raw), dtype)
        assert new.scatter_(axis, i, g) is new and new.is_finished
        np.testing.assert_array_equal(_numpy(new), overwrite)


@pytest.mark.parametrize('rows,width,index_width,index_dtype', [
    (37, 1031, 256, torch.int64),
    (39, 2051, 1024, torch.int32),
    (73, 2048, 1024, torch.int64),
    (137, 1024, 1024, torch.int32),
    (271, 515, 271, torch.int32),
])
def test_wide_gather_and_pending_zero_scatter(rows, width, index_width, index_dtype):
    rng = np.random.default_rng(727)
    data = rng.normal(size=(rows, width)).astype('float32')
    ids = rng.integers(-width, width, (rows, index_width))
    source = np.take_along_axis(data, ids, axis=-1)
    expected = np.zeros_like(data)
    np.add.at(expected, (np.arange(rows)[:, None], ids), source)
    with torch.no_grad(), forbid_backend_fallbacks():
        x, index = _ready(data, torch.float32), _ready(ids, index_dtype)
        gathered = jt.core._rocm_eager_gather(x, -1, index)
        assert gathered is not None and gathered.is_finished and gathered.location() == 'device'
        out = torch.zeros_like(x)
        assert not out.is_finished
        version = out._version
        assert out.scatter_add_(-1, index, gathered) is out
        assert out.is_finished and out.location() == 'device' and out._version == version + 1
        np.testing.assert_array_equal(_numpy(gathered), source)
        np.testing.assert_allclose(_numpy(out), expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16,
                                   torch.float64, torch.int64, torch.int32, torch.bool])
def test_dense_rocm_factories(dtype):
    from jittor.backends.rocm.eager import load
    factory = load().factory
    with torch.no_grad(), forbid_backend_fallbacks():
        x = _ready(np.ones((3, 7)), dtype)
        for fill, public in ((-1, torch.empty_like), (0, torch.zeros_like), (1, torch.ones_like)):
            direct = factory(x, torch.Tensor, '', -2, fill)
            assert direct is not None and not direct.is_finished
            actual = public(x)
            for result in (direct, actual):
                assert type(result) is torch.Tensor and result.dtype == dtype
                assert result.device == x.device and tuple(result.shape) == (3, 7)
                assert result.is_leaf and result.grad_fn is None and not result.requires_grad
                if fill == -1:
                    result.fill_(1)
                result.sync(True)
                assert result.location() == 'device'
                assert result.data_ptr() != x.data_ptr()
                np.testing.assert_array_equal(_numpy(result), np.full((3, 7), max(fill, 0) if fill >= 0 else 1))
        for make in (torch.empty, torch.zeros):
            result = make(3, 7, device='cuda', dtype=dtype)
            assert result.dtype == dtype and result.device == x.device and not result.requires_grad
            if make is torch.zeros:
                np.testing.assert_array_equal(_numpy(result), np.zeros((3, 7)))
            else:
                result.fill_(1)
                result.sync(True)
                assert result.location() == 'device'


def test_rocm_factory_fallback_options():
    from jittor.backends.rocm.eager import load
    factory = load().factory
    x = _ready(np.ones((3, 7)), torch.float32)
    with torch.no_grad(), forbid_backend_fallbacks():
        assert factory(x.T, torch.Tensor, '', -2, 0) is None
        assert factory(x.cpu(), torch.Tensor, '', -2, 0) is None
        with jt.flag_scope(keep_graph=1):
            assert factory(x, torch.Tensor, '', -2, 0) is None
        z = torch.zeros_like(x, dtype=torch.float64)
        assert z.dtype == torch.float64 and z.device == x.device
        np.testing.assert_array_equal(_numpy(z), np.zeros((3, 7)))
        assert torch.zeros_like(x, device='cpu').device.type == 'cpu'
        assert torch.zeros_like(x, device='meta').is_meta
        transposed = torch.ones_like(x.T)
        assert transposed.stride() == x.T.stride()
        with torch.device('cpu'):
            assert torch.zeros_like(x).device == x.device
            assert torch.zeros(3, 7).device.type == 'cpu'
        leaf = torch.ones_like(x, requires_grad=True)
        assert leaf.requires_grad and leaf.is_leaf
    (leaf * 2).sum().backward()
    np.testing.assert_array_equal(_numpy(leaf.grad), np.full((3, 7), 2))
    assert x.grad is None


@pytest.mark.parametrize('name,fill', [('zeros_like', 0), ('ones_like', 1), ('empty_like', -1)])
def test_rocm_like_factory_shortcut_and_delegate_replacement(name, fill, monkeypatch):
    from jittor.compat.torch.installers import factories as f

    with torch.no_grad(), forbid_backend_fallbacks():
        x = _ready(np.ones((3, 7)), torch.float32)
        public = getattr(torch, name)
        public(x)  # warm the launcher and installation context cache
        context = f.get_install_context(jt)
        delegates = context.state['factory_implementations']
        original = delegates[name]
        result = _ready(np.full((3, 7), 3), torch.float32)
        with monkeypatch.context() as m:
            # Exercise the public shortcut, not the fallback inside
            # _invoke_factory (which also admits the C++ factory).
            m.setattr(f, '_invoke_factory', lambda *a: pytest.fail('missed factory shortcut'))
            actual = public(x)
            assert not actual.is_finished and actual.device == x.device
            if fill >= 0:
                np.testing.assert_array_equal(_numpy(actual), np.full((3, 7), fill))
        try:
            f._publish_factory(torch, name, lambda *args, **kwargs: result)
            assert public(x) is result
            f._publish_factory(torch, name, original)
            # Delegate tables may also be replaced without publishing a new
            # public callable (including on installation rollback).
            f.bind_delegates(context, 'factory_implementations',
                             dict(delegates, **{name: lambda *args, **kwargs: result}))
            assert public(x) is result
        finally:
            f._publish_factory(torch, name, original)
            f.bind_delegates(context, 'factory_implementations', delegates)
        # Explicit meta marks must win over even a real ROCm placement.
        x._jittor_torch_meta = True
        assert public(x).is_meta
        del x._jittor_torch_meta
        with jt.flag_scope(keep_graph=1):
            assert f._fast_rocm_like(name, x, fill) is None


def test_pending_zero_and_alias_barriers():
    with torch.no_grad(), forbid_backend_fallbacks():
        x = _ready([[4, 3, 2], [7, 1, 8]], torch.float32)
        ids = _ready([[1, 1], [0, 2]], torch.int64)
        src = torch.gather(x, 1, ids)
        out = torch.zeros_like(x)
        assert out.scatter_add_(1, ids, src) is out
        assert out.is_finished and out.location() == 'device'
        np.testing.assert_array_equal(_numpy(out), [[0, 6, 0], [7, 0, 8]])
        # A live alias or a pending reader must preserve the writeback ordering.
        alias = x[:, :2]
        old = alias * 2
        assert jt.core._rocm_eager_scatter_inplace(x, 1, ids, src, True) is None
        assert x.scatter_add_(1, ids, src) is x
        np.testing.assert_array_equal(_numpy(old), [[8, 6], [14, 2]])
        np.testing.assert_array_equal(_numpy(alias), [[4, 9], [14, 1]])


def test_override_and_graph_fallback():
    with torch.no_grad(), forbid_backend_fallbacks():
        x = _ready([[4, 3, 2], [7, 1, 8]], torch.float32)
        ids = _ready([[1, 1], [0, 2]], torch.int64)
        src = _ready([[1, 2], [3, 4]], torch.float32)
        # Warm both registry decisions before changing the registry, and
        # verify the restored registry admits direct launches again.
        np.testing.assert_array_equal(_numpy(torch.gather(x, 1, ids)), [[3, 3], [7, 8]])
        eager_scatter = jt.core._rocm_eager_scatter_inplace
        warm = torch.zeros_like(x)
        assert eager_scatter(warm, 1, ids, src, True) is warm
        with override_kernel('tensor.gather', 'rocm', lambda *_: src):
            assert torch.gather(x, 1, ids) is src
        np.testing.assert_array_equal(_numpy(torch.gather(x, 1, ids)), [[3, 3], [7, 8]])
        with override_kernel('tensor.scatter', 'rocm', lambda *_: torch.ones_like(x)):
            assert eager_scatter(x, 1, ids, src, True) is None
            assert x.scatter_add_(1, ids, src) is x
        np.testing.assert_array_equal(_numpy(x), np.ones((2, 3)))
        with override_kernel('tensor.setitem', '*', lambda *_: torch.ones_like(x)):
            assert eager_scatter(warm, 1, ids, src, False) is None
        assert eager_scatter(warm, 1, ids, src, True) is warm
        np.testing.assert_array_equal(_numpy(warm), [[0, 6, 0], [6, 0, 8]])
        with jt.flag_scope(keep_graph=2):
            assert jt.core._rocm_eager_gather(x, 1, ids) is None
            assert jt.core._rocm_eager_scatter_inplace(x, 1, ids, src, True) is None
        step = jt.capture_step(lambda a, i: torch.gather(a, 1, i).softmax(-1), record=False)
        try:
            for k in range(5):
                i = _ready([[k % 3, 0], [2, k % 3]], torch.int64)
                actual = step(x, i)
                np.testing.assert_array_equal(_numpy(actual), np.full((2, 2), .5))
            assert step.refused is None and step.stats['replayed'] > 0
        finally:
            step.invalidate()
