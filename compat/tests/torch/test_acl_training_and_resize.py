"""ACL training and eager execution contracts with independent numerical references."""

import numpy as np
import pytest

import jittor as jt
import torch
import torch.nn.functional as F
from jittor._runtime.fallback import forbid_backend_fallbacks


@pytest.fixture(autouse=True)
def acl():
    if not jt.compiler.has_acl:
        pytest.skip("requires a real ACL device")
    from jittor.backends.acl.kernels._soc import supports_fp32_cube

    with jt.flag_scope(use_cuda=1, acl_allow_hf32=int(not supports_fp32_cube())), forbid_backend_fallbacks():
        yield
        jt.sync_all(True)


def host(x):
    assert x.device.type == "npu"
    return x.detach().float().cpu().numpy()


def _launch_counts():
    jt.sync_all(True)
    return tuple(jt.core._acl_training_resize_launch_counts())


def _bilinear(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def _reference_resize(data):
    expected = data.astype("f")
    for axis in (3, 2):
        pos = np.arange(expected.shape[axis] * 2)
        near = pos // 2
        far = np.clip(near + 2 * (pos % 2) - 1, 0, expected.shape[axis] - 1)
        expected = .75 * expected.take(near, axis) + .25 * expected.take(far, axis)
    return expected.astype("e")


@pytest.mark.parametrize("shape", [(2, 3, 3, 5), (4, 17, 11, 9), (8, 64, 28, 28), (5, 13)])
def test_batch_norm_training(shape, monkeypatch):
    from jittor.backends.acl.kernels import normalization

    monkeypatch.setattr(normalization, "_BN_DUMMY_STATS_CACHE", {})
    rng = np.random.default_rng(5)
    data = rng.normal(1, 2, shape).astype("f")
    dy = rng.normal(size=shape).astype("f")
    scale, shift = rng.normal(size=(2, shape[1])).astype("f")
    x, w, b = [torch.tensor(v, device="npu", requires_grad=True) for v in (data, scale, shift)]
    eps = 3e-4
    y = F.batch_norm(x, None, None, w, b, training=True, eps=eps)
    y.backward(torch.tensor(dy, device="npu"))
    axes = (0,) + tuple(range(2, data.ndim))
    broadcast = (1, -1) + (1,) * (data.ndim - 2)
    invstd = 1 / np.sqrt(data.var(axis=axes, keepdims=True) + eps)
    z = (data - data.mean(axis=axes, keepdims=True)) * invstd
    dx = dy - dy.mean(axis=axes, keepdims=True) - z * (dy * z).mean(axis=axes, keepdims=True)
    expected = (z * scale.reshape(broadcast) + shift.reshape(broadcast),
                dx * scale.reshape(broadcast) * invstd, (dy * z).sum(axis=axes), dy.sum(axis=axes))
    for result, reference in zip((y, x.grad, w.grad, b.grad), expected):
        np.testing.assert_allclose(host(result), reference, rtol=3e-4, atol=3e-4)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_select_matmul_gradient_and_view(dtype):
    from jittor.backends.acl.kernels._soc import supports_bfloat16

    if dtype == torch.bfloat16 and not supports_bfloat16():
        pytest.skip("SoC lacks bfloat16")
    rng = np.random.default_rng(71)
    a = rng.integers(-2, 3, size=(11, 16)).astype("f")
    w = rng.integers(-2, 3, size=(5, 16, 7)).astype("f")
    x, weight = [torch.tensor(v, dtype=dtype, device="npu", requires_grad=True)
                 for v in (a, w)]
    outputs = [x @ weight[i] for i in (1, -1, 1)]
    assert all(y.dtype == dtype for y in outputs)
    sum(outputs).float().sum().backward()
    upstream = np.ones((11, 7), dtype="f")
    dw = np.zeros_like(w)
    dw[1] = 2 * (a.T @ upstream)
    dw[-1] = a.T @ upstream
    np.testing.assert_array_equal(host(weight.grad), dw)
    np.testing.assert_array_equal(host(x.grad), upstream @ (2 * w[1] + w[-1]).T)
    view = weight[-2]
    with torch.no_grad():
        view.fill_(3)
    w[-2] = 3
    np.testing.assert_array_equal(host(weight), w)


def test_training_dispatch_after_warmup():
    from torch.utils._python_dispatch import TorchDispatchMode

    observed = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            observed.append(func)
            return func(*args, **(kwargs or {}))

    x = torch.ones((5, 8), device="npu", dtype=torch.float16, requires_grad=True)
    w = torch.ones((3, 8, 4), device="npu", dtype=torch.float16, requires_grad=True)
    host(x @ w[0])
    with Record():
        result = x @ w[1]
    assert torch.ops.aten.mm.default in observed
    np.testing.assert_array_equal(host(result), np.full((5, 4), 8))

    class Override(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            observed.append(func)
            return sentinel

    sentinel = object()
    other = x.as_subclass(Override)
    assert (other @ w[1]) is sentinel
    assert other[1] is sentinel
    assert observed[-1] is torch.Tensor.__getitem__


@pytest.mark.parametrize("height,width,fast", [(19, 48, True), (35, 128, True),
                                                (7, 512, True), (8, 31, False)])
def test_bilinear_half_pixel_edges_and_partial_tiles(height, width, fast):
    from jittor.backends.acl.kernels._soc import soc_name

    rng = np.random.default_rng(43)
    data = rng.standard_normal((3, 101, height, width)).astype("e")
    x = torch.tensor(data, device="npu")
    before = _launch_counts()[1]
    with torch.no_grad():
        y = _bilinear(x)
    admitted = fast and soc_name().startswith("Ascend910B")
    assert _launch_counts()[1] == before + int(admitted)
    expected = _reference_resize(data)
    assert y.dtype == torch.float16
    np.testing.assert_allclose(host(y), expected, rtol=1e-3, atol=1e-4)


def test_reduce_new_bindings_keepdim_axis_and_ties():
    rng = np.random.default_rng(151)
    results = []
    with torch.no_grad():
        for dim, keep in [(-1, False), (-1, False), (1, True), (1, True), (0, False)]:
            data = rng.integers(-8, 9, size=(6, 9, 32)).astype("f")
            x = torch.tensor(data, device="npu")
            jt.sync_all(True)
            for name in ("sum", "mean", "argmax", "argmin"):
                result = getattr(x, name)(dim=dim, keepdim=keep)
                assert result.dtype == (torch.int64 if name.startswith("arg") else torch.float32)
                expected = getattr(np, name)(data, axis=dim)
                if keep:
                    expected = np.expand_dims(expected, dim)
                results.append((x, result, expected))
        for _, result, expected in results:
            np.testing.assert_allclose(host(result), expected, rtol=1e-6, atol=1e-6)


def test_transposed_convolution_changed_inputs_weights_and_stride():
    rng = np.random.default_rng(42)
    results = []
    with torch.no_grad():
        for stride in (2, 2, 1, 1, 2):
            a = rng.integers(-2, 3, size=(2, 4, 7, 9)).astype("e")
            b = rng.integers(-2, 3, size=(4, 3, 3, 2)).astype("e")
            x, w = [torch.tensor(v, device="npu") for v in (a, b)]
            jt.sync_all(True)
            y = F.conv_transpose2d(x, w, stride=stride)
            ref = np.zeros((2, 3, 6 * stride + 3, 8 * stride + 2), dtype="f")
            for row, col in np.ndindex(7, 9):
                i, j = row * stride, col * stride
                ref[:, :, i:i + 3, j:j + 2] += np.einsum("nc,cohw->nohw", a[:, :, row, col], b)
            results.append((x, w, y, ref))
        for _, _, result, expected in results:
            assert result.dtype == torch.float16
            np.testing.assert_array_equal(host(result), expected)


def test_bilinear_training_gradient_and_alignment():
    x = torch.ones((8, 16, 33, 64), device="npu", dtype=torch.float16, requires_grad=True)
    y = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
    y.backward(torch.ones_like(y))
    np.testing.assert_array_equal(host(x.grad), 4)
    with torch.no_grad():
        data = np.linspace(-1, 1, 64, dtype="e")
        source = torch.tensor(np.broadcast_to(data, (8, 16, 33, 64)).copy(), device="npu")
        z = F.interpolate(source, scale_factor=2, mode="bilinear", align_corners=True)
        ref = np.interp(np.linspace(0, 63, 128), np.arange(64), data)
        np.testing.assert_allclose(host(z)[0, 0, 0], ref, atol=1e-3)


def test_reduction_noncontiguous_and_kept_graph():
    data = np.arange(15 * 32, dtype="f").reshape(15, 32)
    x = torch.tensor(data, device="npu")
    with torch.no_grad():
        jt.sync_all(True)
        for value in (x, x.t(), x[1:], x[:, 1:]):
            y = value.sum(-1)
            np.testing.assert_allclose(host(y), host(value).sum(-1))
        with jt.flag_scope(keep_graph=1):
            pending = x.sum(-1)
            assert not pending.is_finished
        np.testing.assert_array_equal(host(pending), data.sum(-1))
        np.testing.assert_array_equal(host(x.sum(-1)), data.sum(-1))


def test_dense_linear_view_gradient_and_hook():
    data = np.arange(60, dtype="f").reshape(3, 4, 5) / 20
    weights = np.arange(30, dtype="f").reshape(2, 3, 5) / 16
    x = torch.tensor(data, device="npu", requires_grad=True)
    w = torch.tensor(weights, device="npu", requires_grad=True)
    b = torch.zeros(3, device="npu", requires_grad=True)
    seen = []
    selected = w[1]
    handle = selected.register_hook(lambda g: seen.append(g))
    try:
        y = F.linear(x.reshape(2, 6, 5), selected, b)
        y.sum().backward()
    finally:
        handle.remove()
    expected = data.reshape(2, 6, 5) @ weights[1].T
    np.testing.assert_allclose(host(y), expected, atol=1e-5)
    dw = np.zeros_like(weights)
    dw[1] = data.sum(axis=(0, 1))
    np.testing.assert_allclose(host(w.grad), dw, atol=1e-5)
    assert len(seen) == 1
    np.testing.assert_allclose(host(seen[0]), dw[1], atol=1e-5)
    np.testing.assert_array_equal(host(b.grad), 12)
    np.testing.assert_allclose(host(x.grad), np.broadcast_to(weights[1].sum(0), data.shape))


@pytest.mark.parametrize("pending", [False, True])
def test_hf32_zero_overrides_legacy_attribute(monkeypatch, pending):
    from jittor.backends.acl.kernels._soc import allow_reduced_precision, supports_fp32_cube
    from jittor.backends.acl.kernels.ops.matmul_op import mapped_matmul

    if not supports_fp32_cube():
        pytest.skip("requires full FP32 cube arithmetic")
    monkeypatch.setattr(jt, "acl_allow_hf32", True, raising=False)
    a = np.full((16, 64), 1.0003, dtype="f")
    b = np.full((64, 16), 1.0007, dtype="f")
    with torch.no_grad(), jt.flag_scope(acl_allow_hf32=0):
        assert not allow_reduced_precision()
        x, w, linear_w = [torch.tensor(v, device="npu") for v in (a, b, b.T.copy())]
        jt.sync_all(True)
        if pending:
            with jt.flag_scope(keep_graph=1):
                x, w, linear_w = x + 0., w + 0., linear_w + 0.
        assert all(bool(v.is_finished) != pending for v in (x, w, linear_w))
        direct = x @ w
        python_route = mapped_matmul(x, w)
        linear = jt.core._acl_fast_linear(x, linear_w, None)
        assert linear is not None
        assert bool(direct.is_finished) != pending
        assert bool(python_route.is_finished) != pending
        for y in (direct, python_route, linear, F.linear(x, linear_w)):
            np.testing.assert_allclose(host(y), a @ b, atol=1e-4, rtol=1e-5)


def test_training_matmul_runner_replacement_after_warmup(monkeypatch):
    from jittor.backends.acl.kernels import neural

    x = torch.ones((7, 16), device="npu", dtype=torch.float16, requires_grad=True)
    w = torch.ones((16, 8), device="npu", dtype=torch.float16, requires_grad=True)
    np.testing.assert_array_equal(host(x @ w), 16)
    calls = []

    class Replacement(neural.MatmulACL):
        def __call__(self, a, b):
            calls.append((tuple(a.shape), tuple(b.shape)))
            return super().__call__(a, b) + 1

    with monkeypatch.context() as patch:
        patch.setattr(neural, "MatmulACL", Replacement)
        y = x @ w
        np.testing.assert_array_equal(host(y), 17)
        assert calls == [((7, 16), (16, 8))]
    y.sum().backward()
    np.testing.assert_array_equal(host(x.grad), 8)
    np.testing.assert_array_equal(host(x @ w), 16)


@pytest.mark.parametrize("index", [3, -4])
def test_integer_index_out_of_bounds(index):
    x = torch.ones((3, 4, 5), device="npu", requires_grad=True)
    with pytest.raises(IndexError):
        x[index]


def test_scalar_ellipsis_assignment():
    x = torch.tensor(2., device="npu")
    x[...] = -3.5
    assert tuple(x.shape) == () and x.item() == -3.5 and not x.requires_grad
    x[...] = torch.tensor(7., device="npu")
    assert tuple(x.shape) == () and x.item() == 7. and not x.requires_grad


@pytest.mark.parametrize("operation", ["indexed", "matmul", "linear"])
def test_mutated_saved_tensor_rejected(operation):
    x = torch.ones((4, 16), device="npu", dtype=torch.float16, requires_grad=True)
    w = torch.ones((3, 16, 16), device="npu", dtype=x.dtype, requires_grad=True)
    selected = w[1]
    if operation == "indexed":
        # Multiply saves the view itself. FP16 square widens to a copy.
        y = selected * selected
    elif operation == "matmul":
        y = x @ selected
    else:
        y = F.linear(x, selected)
    loss = y.sum()
    with torch.no_grad():
        w.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


@pytest.mark.parametrize("linear", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
def test_weight_history_after_alias_mutation(linear, frozen):
    x = torch.ones((5, 16), dtype=torch.float16, device="npu", requires_grad=True)
    base = torch.ones((2, 16, 16), dtype=x.dtype, device="npu", requires_grad=not frozen)
    weight = base[0]
    with torch.no_grad():
        base[0].fill_(3)
    calls = []
    handle = None if frozen else weight.register_hook(lambda g: calls.append(g))
    try:
        y = F.linear(x, weight) if linear else x @ weight
        y.sum().backward()
    finally:
        if handle is not None:
            handle.remove()
    np.testing.assert_array_equal(host(y), 48)
    np.testing.assert_array_equal(host(x.grad), 48)
    if frozen:
        assert base.grad is None and not calls
    else:
        assert len(calls) == 1
        np.testing.assert_array_equal(host(calls[0]), 5)
        np.testing.assert_array_equal(host(base.grad)[0], 5)
        np.testing.assert_array_equal(host(base.grad)[1], 0)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("strided_grad", [False, True])
def test_batch_norm_running_buffers_and_backward(monkeypatch, training, strided_grad):
    from jittor.backends.acl.kernels import normalization
    from jittor.backends.acl.kernels._soc import optional_aclnn_pair_available, soc_name

    monkeypatch.setattr(normalization, "_BN_DUMMY_STATS_CACHE", {})
    rng = np.random.default_rng(89)
    a = rng.normal(size=(3, 8, 7, 9)).astype("f")
    dy = rng.normal(size=a.shape).astype("f")
    scale, shift, mean = rng.normal(size=(3, 8)).astype("f")
    var = rng.uniform(.4, 2., size=8).astype("f")
    x, w, b = [torch.tensor(v, device="npu", requires_grad=True) for v in (a, scale, shift)]
    rm, rv = [torch.tensor(v.copy(), device="npu") for v in (mean, var)]
    if strided_grad:
        grad = torch.tensor(dy.swapaxes(2, 3).copy(), device="npu").transpose(2, 3)
        assert not grad.is_contiguous()
    else:
        grad = torch.tensor(dy, device="npu")
    eps = 1e-4
    before = _launch_counts()[0]
    y = F.batch_norm(x, rm, rv, w, b, training=training, momentum=.25, eps=eps)
    y.backward(grad)
    launches = _launch_counts()[0] - before
    if not training:
        assert launches == 0
    elif not strided_grad and soc_name().startswith("Ascend910B") and optional_aclnn_pair_available(
            "aclnnFastBatchNormBackward"):
        assert launches == 1
    axes = (0, 2, 3)
    channel = (1, -1, 1, 1)
    mu = a.mean(axis=axes) if training else mean
    variance = a.var(axis=axes) if training else var
    inv = 1 / np.sqrt(variance.reshape(channel) + eps)
    z = (a - mu.reshape(channel)) * inv
    dx = dy
    if training:
        dx = dy - dy.mean(axis=axes, keepdims=True) - z * (dy * z).mean(axis=axes, keepdims=True)
        mean = .75 * mean + .25 * mu
        var = .75 * var + .25 * a.var(axis=axes, ddof=1)
    for actual, expected in ((rm, mean), (rv, var), (y, z * scale.reshape(channel) + shift.reshape(channel)),
                             (x.grad, dx * scale.reshape(channel) * inv),
                             (w.grad, (dy * z).sum(axis=axes)), (b.grad, dy.sum(axis=axes))):
        np.testing.assert_allclose(host(actual), expected, rtol=2e-4, atol=2e-4)


def test_batch_norm_nan_propagation(monkeypatch):
    from jittor.backends.acl.kernels import normalization

    monkeypatch.setattr(normalization, "_BN_DUMMY_STATS_CACHE", {})
    a = np.arange(192, dtype="f").reshape(2, 4, 4, 6)
    a[0, 2, 0, 0] = np.nan
    x = torch.tensor(a, device="npu", requires_grad=True)
    y = F.batch_norm(x, None, None, training=True)
    y.backward(torch.ones_like(y))
    for value in (host(y), host(x.grad)):
        assert np.isnan(value[:, 2]).all()
        assert np.isfinite(value[:, [0, 1, 3]]).all()


@pytest.mark.parametrize("shape", [(0, 4, 5, 7), (3, 4, 0, 5)])
def test_batch_norm_empty(shape):
    layer = torch.nn.BatchNorm2d(4).to("npu").eval()
    before = _launch_counts()
    with torch.no_grad():
        y = layer(torch.empty(shape, device="npu"))
    assert tuple(y.shape) == shape and y.numel() == 0 and y.device.type == "npu"
    assert _launch_counts() == before


@pytest.mark.parametrize("view", ["offset", "stride", "height_one", "width_one"])
def test_resize_view_and_singleton_edges(view):
    rng = np.random.default_rng(62)
    shape = (4, 16, 65, 64)
    if view == "height_one":
        shape = (4, 16, 1, 64)
    elif view == "width_one":
        shape = (4, 16, 65, 1)
    if view == "offset":
        arr = rng.normal(size=np.prod(shape) + 1).astype("e")
        x = torch.tensor(arr, device="npu")[1:].reshape(shape)
        data = arr[1:].reshape(shape)
    elif view == "stride":
        arr = rng.normal(size=shape[:-1] + (128,)).astype("e")
        x = torch.tensor(arr, device="npu")[..., ::2]
        assert not x.is_contiguous()
        data = arr[..., ::2]
    else:
        data = rng.normal(size=shape).astype("e")
        x = torch.tensor(data, device="npu")
    with torch.no_grad():
        before = _launch_counts()[1]
        y = _bilinear(x)
        actual = host(y)
        if view in ("height_one", "width_one"):
            assert _launch_counts()[1] == before
    np.testing.assert_allclose(actual, _reference_resize(data), rtol=1e-3, atol=1e-4)


def test_resize_capture_uses_recordable_kernel_and_recovers():
    from jittor.backends.acl.kernels._soc import soc_name

    if not soc_name().startswith("Ascend910B"):
        pytest.skip("requires 910B graph capture")
    with torch.no_grad():
        x = torch.ones((8, 16, 33, 64), dtype=torch.float16, device="npu")
        before = _launch_counts()[1]
        _bilinear(x).sync(True, False)
        assert _launch_counts()[1] == before + 1
        assert jt.core.graph_capture_begin()
        try:
            y = _bilinear(x)
            y.sync(False, False)
        finally:
            handle = jt.core.graph_capture_end()
        assert handle, jt.core.graph_capture_refusal()
        try:
            for value in (2., -3.):
                x.fill_(value)
                jt.sync_all(True)
                jt.core.graph_launch(handle)
                jt.sync_all(True)
                np.testing.assert_array_equal(host(y), value)
            assert _launch_counts()[1] == before + 1
        finally:
            jt.core.graph_release(handle)
        np.testing.assert_array_equal(host(_bilinear(x)), -3)
        assert _launch_counts()[1] == before + 2


def test_low_threshold_immediate_sync_and_backward():
    with jt.flag_scope(auto_flush_ops=1, async_flush_ops=1, async_execution=1, async_min_caller_us=0):
        x = torch.ones((8, 16), dtype=torch.float16, device="npu", requires_grad=True)
        w = torch.ones((16, 16), dtype=x.dtype, device="npu")
        for _ in range(4):
            y = (x + 1) @ w
            y.sync(True, False)
            np.testing.assert_array_equal(host(y), 32)
        y.sum().backward()
        np.testing.assert_array_equal(host(x.grad), 16)


def test_low_threshold_error_propagation_and_recovery():
    with jt.flag_scope(auto_flush_ops=1, async_flush_ops=1, async_execution=1, async_min_caller_us=0):
        w = torch.ones((5, 16), device="npu", requires_grad=True)
        ids = torch.tensor([0, 5], dtype=torch.int64, device="npu")
        with pytest.raises(RuntimeError, match="embedding index out of range"):
            F.embedding(ids, w).sync(True, False)
        valid = torch.tensor([1, 2], dtype=torch.int64, device="npu")
        np.testing.assert_array_equal(host(F.embedding(valid, w)), 1)
