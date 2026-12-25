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
        # Genuine meta tensors and explicit device="meta" must bypass ROCm shortcuts.
        meta_x = torch.empty(x.shape, dtype=x.dtype, device="meta")
        assert f._fast_rocm_like(name, meta_x, fill) is None
        assert public(meta_x).is_meta
        assert public(x, device="meta").is_meta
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


def test_none_object_state_no_system_error():
    from jittor.backends.rocm.kernels.grad_ops import _clip_l2_source

    rng = np.random.default_rng(401)
    raw = rng.normal(size=(4, 8)).astype('float32')
    with torch.no_grad(), forbid_backend_fallbacks():
        x = _ready(raw, torch.float32)
        w = _ready(rng.normal(size=(8,)).astype('float32'), torch.float32)
        b = _ready(rng.normal(size=(8,)).astype('float32'), torch.float32)
        x.__dict__['_torch_object_state'] = None
        w.__dict__['_torch_object_state'] = None
        b.__dict__['_torch_object_state'] = None
        linear = torch.nn.Linear(8, 5, device='cuda').eval()
        norm = torch.nn.LayerNorm(8, device='cuda').eval()
        jt.sync([linear.weight, linear.bias, norm.weight, norm.bias], True)
        linear.weight.__dict__['_torch_object_state'] = None
        norm.weight.__dict__['_torch_object_state'] = None

        g = jt.core._rocm_eager_gelu(x, False)
        s = jt.core._rocm_eager_softmax(x, -1, False)
        ln = jt.core._rocm_eager_layer_norm(x, (8,), w, b, 1e-5)
        cloned = x.clone()
        fg = torch.nn.functional.gelu(x)
        ly = linear(x)
        ny = norm(x)
        for out in (g, s, ln, cloned, fg, ly, ny):
            assert out is not None
            out.sync(True)
            assert type(out) is torch.Tensor and out.location() == 'device'
        np.testing.assert_array_equal(_numpy(cloned), raw)

        g1 = _ready([3.0, 0.0], torch.float32)
        g2 = _ready([0.0, 4.0], torch.float32)
        g1.__dict__['_torch_object_state'] = None
        clip_norm = jt.core._try_rocm_clip_grad_l2([g1, g2], torch.Tensor, 2.5, _clip_l2_source(2))
        assert clip_norm is not None
        np.testing.assert_allclose(float(_numpy(clip_norm)), 5.0, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(_numpy(g1), [1.5, 0.0], rtol=1e-5, atol=1e-5)


def test_scatter_preserves_version_and_requires_grad_under_no_grad():
    base = _ready([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], torch.float32)
    ids = _ready([[0, 2], [1, 0]], torch.int64)
    src = _ready([[7.0, 8.0], [9.0, 10.0]], torch.float32)

    with torch.no_grad(), forbid_backend_fallbacks():
        pending_zero = torch.zeros_like(base)
        assert not pending_zero.is_finished
        assert jt.core._rocm_eager_scatter_inplace(pending_zero, 1, ids, src, False) is pending_zero
        assert pending_zero.is_finished and pending_zero._version == 1
        np.testing.assert_array_equal(_numpy(pending_zero), [[7.0, 0.0, 8.0], [10.0, 9.0, 0.0]])

    pending_grad = torch.zeros_like(base, requires_grad=True)
    assert not pending_grad.is_finished and pending_grad.requires_grad
    with torch.no_grad(), forbid_backend_fallbacks():
        assert pending_grad.scatter_(1, ids, src) is pending_grad
    assert pending_grad._version == 1
    assert pending_grad.requires_grad and pending_grad.is_leaf
    pending_grad.sync(True)
    assert pending_grad.location() == 'device'
    np.testing.assert_array_equal(_numpy(pending_grad), [[7.0, 0.0, 8.0], [10.0, 9.0, 0.0]])
    (pending_grad * 2.0).sum().backward()
    np.testing.assert_array_equal(_numpy(pending_grad.grad), np.full((2, 3), 2.0))

    ready_leaf = _ready(np.zeros((2, 3), dtype='float32'), torch.float32).requires_grad_(True)
    ready_leaf.sync(True)
    assert ready_leaf.is_finished and ready_leaf.requires_grad
    with torch.no_grad(), forbid_backend_fallbacks():
        assert jt.core._rocm_eager_scatter_inplace(ready_leaf, 1, ids, src, False) is ready_leaf
    assert ready_leaf.is_finished and ready_leaf._version == 1
    assert ready_leaf.requires_grad and ready_leaf.is_leaf
    np.testing.assert_array_equal(_numpy(ready_leaf), [[7.0, 0.0, 8.0], [10.0, 9.0, 0.0]])
    (ready_leaf * 3.0).sum().backward()
    np.testing.assert_array_equal(_numpy(ready_leaf.grad), np.full((2, 3), 3.0))


def test_rocm_shortcuts_decline_torch_function_subclasses(monkeypatch):
    import importlib
    native_linear_fn = importlib.import_module('jittor.nn.functional.linear')
    from jittor.backends.rocm.kernels import normalization as rocm_norm_kernels

    class TrackedSub(torch.Tensor):
        calls = []

        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            cls.calls.append(func)
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **({} if kwargs is None else kwargs))

    class Nested(torch.nn.Module):
        def __init__(self, child):
            super().__init__()
            self.child = child

        def forward(self, inp):
            return self.child(inp)

    rng = np.random.default_rng(512)
    with torch.no_grad(), forbid_backend_fallbacks(), jt.flag_scope(auto_graph_replay=0):
        x = _ready(rng.normal(size=(3, 8)).astype('float32'), torch.float32)
        linear = torch.nn.Linear(8, 5, device='cuda').eval()
        norm = torch.nn.LayerNorm(8, device='cuda').eval()
        jt.sync([linear.weight, linear.bias, norm.weight, norm.bias], True)
        lin_model, norm_model = Nested(linear), Nested(norm)

        # Warm module publication and verify standard Tensor + Parameter take native ROCm shortcuts.
        direct_lin = jt.core._rocm_linear_inference(x, linear.weight, linear.bias)
        assert direct_lin is not None
        _numpy(lin_model(x))
        ref_norm = _numpy(norm_model(x))

        x_sub = x.as_subclass(TrackedSub)
        assert jt.core._rocm_linear_inference(x_sub, linear.weight, linear.bias) is None
        TrackedSub.calls.clear()
        out_flin = torch.nn.functional.linear(x_sub, linear.weight, linear.bias)
        assert torch.nn.functional.linear in TrackedSub.calls
        np.testing.assert_allclose(_numpy(out_flin), _numpy(direct_lin), rtol=1e-5, atol=1e-5)

        unpacked_hits = []
        orig_unpacked = native_linear_fn._unpacked_linear
        monkeypatch.setattr(native_linear_fn, '_unpacked_linear',
                            lambda *a, **kw: (unpacked_hits.append(type(a[0])), orig_unpacked(*a, **kw))[1])
        np.testing.assert_allclose(_numpy(lin_model(x)), _numpy(direct_lin), rtol=1e-5, atol=1e-5)
        assert unpacked_hits == []
        TrackedSub.calls.clear()
        out_lin = lin_model(x_sub)
        assert unpacked_hits == [TrackedSub] or torch.nn.functional.linear in TrackedSub.calls
        np.testing.assert_allclose(_numpy(out_lin), _numpy(direct_lin), rtol=1e-5, atol=1e-5)

        ln_py_hits = []
        orig_rocm_ln = rocm_norm_kernels.layer_norm
        monkeypatch.setattr(rocm_norm_kernels, 'layer_norm',
                            lambda *a, **kw: (ln_py_hits.append(type(a[0])), orig_rocm_ln(*a, **kw))[1])
        np.testing.assert_allclose(_numpy(norm_model(x)), ref_norm, rtol=1e-5, atol=1e-5)
        assert ln_py_hits == []
        TrackedSub.calls.clear()
        out_norm = norm_model(x_sub)
        assert ln_py_hits == [TrackedSub] or torch.nn.functional.layer_norm in TrackedSub.calls
        np.testing.assert_allclose(_numpy(out_norm), ref_norm, rtol=1e-5, atol=1e-5)

        a_np = rng.integers(-15, 16, size=(8, 16), dtype='int8')
        b_np = rng.integers(-15, 16, size=(16, 8), dtype='int8')
        a = _ready(a_np, torch.int8)
        b = _ready(b_np, torch.int8)
        assert jt.core._rocm_int_mm(a, b) is not None
        a_sub = a.as_subclass(TrackedSub)
        b_sub = b.as_subclass(TrackedSub)
        assert jt.core._rocm_int_mm(a_sub, b) is None
        assert jt.core._rocm_int_mm(a, b_sub) is None
        TrackedSub.calls.clear()
        mm_out = torch._int_mm(a_sub, b)
        np.testing.assert_array_equal(_numpy(mm_out), a_np.astype('int32') @ b_np.astype('int32'))


def test_rocm_clone_preserves_0d_scalar_marker():
    with torch.no_grad(), forbid_backend_fallbacks():
        plain_1d = _ready([3.5], torch.float32)
        assert jt.core._try_eager_rocm_clone(plain_1d) is not None

        native_0d = torch.tensor(3.5, dtype=torch.float32, device='cuda')
        native_0d.sync(True)
        cloned_0d = native_0d.clone()
        cloned_0d.sync(True)
        assert type(cloned_0d) is torch.Tensor and cloned_0d.location() == 'device'
        assert cloned_0d.ndim == 0 and cloned_0d.shape == torch.Size(())
        assert float(cloned_0d.cpu().item()) == 3.5

        fallback_seen = []
        bound = jt.core._bind_rocm_clone(
            torch.Tensor,
            lambda self, *a, **kw: (fallback_seen.append(self.ndim), self)[1],
        )

        marked = torch.tensor(3.5, dtype=torch.float32, device='cuda')
        marked.sync(True)
        marked._torch_0d = True
        assert marked.ndim == 0 and marked.shape == torch.Size(())
        assert jt.core._try_eager_rocm_clone(marked) is None
        bound.__get__(marked, torch.Tensor)()
        assert fallback_seen == [0]
        cloned_marked = marked.clone()
        cloned_marked.sync(True)
        assert cloned_marked.ndim == 0 and cloned_marked.shape == torch.Size(())
        assert float(cloned_marked.cpu().item()) == 3.5

        legacy = torch.tensor(4.25, dtype=torch.float32, device='cuda')
        legacy.sync(True)
        legacy.__dict__['_torch_0d'] = True
        assert legacy.ndim == 0 and legacy.shape == torch.Size(())
        assert jt.core._try_eager_rocm_clone(legacy) is None
        bound.__get__(legacy, torch.Tensor)()
        assert fallback_seen == [0, 0]
        cloned_legacy = legacy.clone()
        cloned_legacy.sync(True)
        assert cloned_legacy.ndim == 0 and cloned_legacy.shape == torch.Size(())
        assert float(cloned_legacy.cpu().item()) == 4.25


def test_rocm_clip_grad_declines_shared_storage_and_data_views():
    from jittor.backends.rocm.kernels.grad_ops import _clip_l2_source

    source = _clip_l2_source(2)
    p1 = torch.nn.Parameter(_ready([1.0, 2.0], torch.float32))
    p2 = torch.nn.Parameter(_ready([3.0, 4.0], torch.float32))
    shared_buf = _ready([3.0, 0.0], torch.float32)
    p1.grad = shared_buf.view_as(p1)
    p2.grad = _ready([0.0, 4.0], torch.float32)
    assert jt.core._try_rocm_clip_grad_l2([p1.grad, p2.grad], torch.Tensor, 2.5, source) is None
    total = torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=2.5)
    np.testing.assert_allclose(float(_numpy(total)), 5.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_numpy(p1.grad), [1.5, 0.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_numpy(shared_buf), [1.5, 0.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_numpy(p2.grad), [0.0, 2.0], rtol=1e-5, atol=1e-5)

    owner = _ready([6.0, 0.0], torch.float32)
    data_alias = owner.data
    g2 = _ready([0.0, 8.0], torch.float32)
    assert jt.core._try_rocm_clip_grad_l2([data_alias, g2], torch.Tensor, 5.0, source) is None
    p1.grad = data_alias
    p2.grad = g2
    total2 = torch.nn.utils.clip_grad_norm_([p1, p2], max_norm=5.0)
    np.testing.assert_allclose(float(_numpy(total2)), 10.0, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_numpy(p1.grad), [3.0, 0.0], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_numpy(p2.grad), [0.0, 4.0], rtol=1e-5, atol=1e-5)


def test_mixed_var_and_torch_tensor_cat_preserves_tensor_type():
    with torch.no_grad(), forbid_backend_fallbacks():
        v = jt.array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype='float32')).stop_grad()
        v.sync(True)
        t = _ready([[5.0, 6.0], [7.0, 8.0]], torch.float32)
        joined = torch.cat([v, t], dim=1)
        joined.sync(True)
        assert type(joined) is torch.Tensor
        assert joined.location() == 'device'
        np.testing.assert_array_equal(_numpy(joined), [[1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 7.0, 8.0]])
