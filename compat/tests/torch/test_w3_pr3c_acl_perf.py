"""ACL convolution and BatchNorm launch contracts and Torch selection semantics."""

import numpy as np
import pytest

import jittor as jt
import torch
import torch.nn.functional as F
from jittor._runtime.fallback import forbid_backend_fallbacks

HAS_ACL = getattr(jt.compiler, "has_acl", False)


@pytest.fixture
def acl():
    if not HAS_ACL:
        pytest.skip("requires ACL")
    from jittor.backends.acl.kernels._soc import soc_name
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        yield soc_name().startswith("Ascend910B")
        jt.sync_all(True)
    assert jt.core.backend_fallback_count() == before


@pytest.fixture
def conv(acl):
    from jittor.backends.acl.kernels._soc import supports_fp32_cube
    with jt.flag_scope(acl_allow_hf32=int(not supports_fp32_cube())):
        yield acl


def counts():
    jt.sync_all(True)
    return tuple(jt.core._acl_conv_bn_launch_counts())


def host(x, device="npu"):
    assert x.device.type == device
    return x.detach().float().cpu().numpy()


@pytest.mark.parametrize("grad_input,grad_weight,bias", [
    (False, True, False), (False, True, True), (True, False, False), (True, True, True),
])
def test_conv_gradient_selection(conv, grad_input, grad_weight, bias):
    # A nonuniform VJP distinguishes the two sides of the stride.
    image = np.arange(2 * 3 * 9 * 9, dtype="f").reshape(2, 3, 9, 9) % 5
    kernel = np.arange(4 * 3 * 3 * 3, dtype="f").reshape(4, 3, 3, 3) % 3 - 1
    x = torch.tensor(image, device="npu", requires_grad=grad_input)
    w = torch.tensor(kernel, device="npu", requires_grad=grad_weight)
    b = torch.zeros(4, device="npu", requires_grad=True) if bias else None
    y = F.conv2d(x, w, b, stride=2, padding=1)
    upstream = np.arange(y.numel(), dtype="f").reshape(tuple(y.shape)) % 7
    padded = np.pad(image, ((0, 0), (0, 0), (1, 1), (1, 1)))
    dx, dw = np.zeros_like(padded), np.zeros_like(kernel)
    expected = np.zeros_like(upstream)
    for i in range(3):
        for j in range(3):
            roi = np.s_[:, :, i:i + 9:2, j:j + 9:2]
            expected += np.einsum("nchw,oc->nohw", padded[roi], kernel[:, :, i, j])
            dx[roi] += np.einsum("nohw,oc->nchw", upstream, kernel[:, :, i, j])
            dw[:, :, i, j] = np.einsum("nohw,nchw->oc", upstream, padded[roi])
    np.testing.assert_array_equal(host(y), expected)
    seen = []
    hook = x.register_hook(lambda grad: seen.append(grad)) if grad_input else None
    try:
        y.backward(torch.tensor(upstream, device="npu"))
    finally:
        if hook is not None:
            hook.remove()
    if grad_input:
        assert len(seen) == 1
        np.testing.assert_array_equal(host(seen[0]), dx[:, :, 1:-1, 1:-1])
        np.testing.assert_array_equal(host(x.grad), host(seen[0]))
    else:
        assert x.grad is None
    if grad_weight:
        np.testing.assert_array_equal(host(w.grad), dw)
    else:
        assert w.grad is None
    if bias:
        np.testing.assert_array_equal(host(b.grad), upstream.sum((0, 2, 3)))


def test_conv_hook_observes_joint_backward(conv):
    x = torch.ones((2, 3, 8, 8), device="npu")
    w = torch.ones((4, 3, 1, 1), device="npu", requires_grad=True)
    y = F.conv2d(x, w)
    seen = []
    before = counts()
    hook = y.grad_fn.register_hook(lambda inputs, outputs: seen.append(inputs))
    try:
        y.sum().backward()
    finally:
        hook.remove()
    assert len(seen) == 1
    if conv:
        assert counts()[1] == before[1] + 1
    dx, dw, db = seen[0]
    assert dx is None and db is None
    np.testing.assert_array_equal(host(dw), np.full(tuple(w.shape), 128))
    np.testing.assert_array_equal(host(w.grad), np.full(tuple(w.shape), 128))


@pytest.mark.parametrize("requires_grad", [False, True])
def test_conv_transposed_input_and_frozen_base(conv, requires_grad):
    data = np.arange(2 * 3 * 8 * 6, dtype="f").reshape(2, 3, 8, 6) % 5
    base = torch.tensor(data, device="npu", requires_grad=requires_grad)
    w = torch.ones((4, 3, 1, 1), device="npu", requires_grad=True)
    y = F.conv2d(base.transpose(2, 3), w)
    y.sum().backward()
    dw = np.broadcast_to(data.sum((0, 2, 3))[None, :, None, None], (4, 3, 1, 1))
    np.testing.assert_array_equal(host(w.grad), dw)
    if requires_grad:
        np.testing.assert_array_equal(host(base.grad), np.full(data.shape, 4))
    else:
        assert base.grad is None


@pytest.mark.parametrize("shape,strided", [
    ((8, 16, 80, 80), False), ((17, 128, 7, 19), False), ((8, 16, 81, 80), False),
    ((8, 64, 24, 32), True), ((8, 17, 48, 48), False),
])
def test_eval_channel_groups_and_views(acl, shape, strided):
    rng = np.random.default_rng(43)
    data = rng.normal(size=shape).astype("float16")
    data[0, 0, 0, :3] = [np.nan, np.inf, -np.inf]
    x = torch.tensor(data, device="npu")
    if strided:
        data = data.swapaxes(2, 3)
        x = x.transpose(2, 3)
    params = rng.normal(size=(4, shape[1])).astype("float16")
    params[1] = np.abs(params[1]) + 0.125
    mean, var, weight, bias = (torch.tensor(p, device="npu") for p in params)
    m, v, w, b = params.astype("f")[:, None, :, None, None]
    eps = 0.03125
    before = counts()
    with torch.no_grad():
        out = F.batch_norm(x, mean, var, weight, bias, training=False, eps=eps)
    ref = ((data.astype("f") - m) * w / np.sqrt(v + eps) + b).astype("float16")
    assert out.dtype == torch.float16
    np.testing.assert_allclose(host(out), ref, rtol=1e-3, atol=2e-3, equal_nan=True)
    if acl:
        assert counts()[0] == before[0] + int(not strided and shape[1] % 16 == 0)
    np.testing.assert_array_equal(host(mean), params[0])
    np.testing.assert_array_equal(host(var), params[1])


def test_eval_grad_and_empty(acl):
    layer = torch.nn.BatchNorm2d(32, eps=0.125).to(device="npu", dtype=torch.float16).eval()
    with torch.no_grad():
        empty = layer(torch.empty((0, 32, 32, 32), device="npu", dtype=torch.float16))
        assert empty.numel() == 0 and empty.device.type == "npu"
    x = torch.ones((8, 32, 32, 32), device="npu", dtype=torch.float16, requires_grad=True)
    with torch.no_grad():
        expected = host(layer(x))
    y = layer(x)
    np.testing.assert_allclose(host(y), expected, atol=1e-3)
    y.float().sum().backward()
    np.testing.assert_allclose(host(x.grad), np.full(tuple(x.shape), 1 / np.sqrt(1.125)), atol=1e-3)


@pytest.fixture(params=["cpu", "npu"] if HAS_ACL else ["cpu"])
def index_device(request):
    if request.param == "npu":
        request.getfixturevalue("acl")
        yield "npu"
    else:
        with jt.flag_scope(use_cuda=0):
            yield "cpu"


@pytest.mark.parametrize("column", [0, -1])
def test_integer_selection_view_and_gradient(index_device, column):
    data = np.arange(2 * 3 * 4 * 5, dtype="f").reshape(2, 3, 4, 5)
    base = torch.tensor(data, device=index_device, requires_grad=True)
    x = base.transpose(0, 1)
    selected = x[:, :, column]
    np.testing.assert_array_equal(host(selected, index_device), data.swapaxes(0, 1)[:, :, column])
    selected.sum().backward()
    expected = np.zeros_like(data)
    expected[:, :, column] = 1
    np.testing.assert_array_equal(host(base.grad, index_device), expected)
    with torch.no_grad():
        selected.fill_(9)
    data[:, :, column] = 9
    np.testing.assert_array_equal(host(base, index_device), data)


def test_integer_selection_keeps_other_index_rules(index_device):
    data = np.arange(24, dtype="f").reshape(2, 3, 4)
    x = torch.tensor(data, device=index_device)
    calls = []

    class Index:
        def __index__(self):
            calls.append(1)
            return 1

    np.testing.assert_array_equal(host(x[:, :, Index()], index_device), data[:, :, 1])
    assert calls == [1]
    np.testing.assert_array_equal(host(x[:, :, True], index_device), data[:, :, True])
    with pytest.raises(IndexError):
        x[:, :, :, 0]


def test_select_dispatch_mode_and_wrapper_protocols(index_device):
    from torch.utils._python_dispatch import TorchDispatchMode

    events = []
    x = torch.arange(24, dtype=torch.float32, device=index_device).reshape(2, 3, 4)
    # Exercise the cached C++ getitem entry as well as the Python frontend.
    with torch.no_grad():
        expected = x[:, :, 0]

    class Recorder(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            events.append((func, args[1:]))
            return func(*args, **(kwargs or {}))

    with torch.no_grad(), Recorder():
        actual = x[:, :, 0]
    assert events == [(torch.ops.aten.select.int, (2, 0))]
    np.testing.assert_array_equal(host(actual, index_device), host(expected, index_device))

    class Wrapper(torch.Tensor):
        def __new__(cls, inner):
            return torch.Tensor._make_wrapper_subclass(
                cls, inner.shape, strides=inner.stride(), dtype=inner.dtype, device=inner.device)

        def __init__(self, inner):
            self.inner = inner

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            events.append((func, args[1:]))
            return func(args[0].inner, *args[1:], **(kwargs or {}))

    class Override(Wrapper):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, args[1:]))
            return args[0].inner[args[1]]

    events.clear()
    actual = Wrapper(x)[:, :, 0]
    assert events == [(torch.ops.aten.select.int, (2, 0))]
    np.testing.assert_array_equal(host(actual, index_device), host(expected, index_device))
    events.clear()
    actual = Override(x)[:, :, 0]
    assert events == [(torch.Tensor.__getitem__, ((slice(None), slice(None), 0),))]
    np.testing.assert_array_equal(host(actual, index_device), host(expected, index_device))


@pytest.mark.parametrize("extent,index", [(4, 4), (4, -5), (0, 0), (0, -1)])
def test_selection_bounds(index_device, extent, index):
    x = torch.empty((2, 3, extent), device=index_device)
    with pytest.raises(IndexError):
        x[:, :, index]


def test_non_integer_indices(index_device):
    data = np.arange(24, dtype="f").reshape(2, 3, 4)
    x = torch.tensor(data, device=index_device)
    indices = np.array([3, 0], dtype=np.int64)
    for index, ref in [
        (torch.tensor(2, device=index_device), 2),
        (np.bool_(True), True),
        (torch.tensor(indices, device=index_device), indices),
        (indices, indices),
        (Ellipsis, Ellipsis),
        (None, None),
    ]:
        np.testing.assert_array_equal(host(x[:, :, index], index_device), data[:, :, ref])


def test_select_mode_validates_before_replacement(index_device):
    from torch.utils._python_dispatch import TorchDispatchMode

    x = torch.ones((2, 3, 4), device=index_device)
    empty = torch.empty((2, 3, 0), device=index_device)
    replacement = torch.zeros((2, 3), device=index_device)
    calls = []

    class Replace(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            calls.append((func, args[1:]))
            return replacement

    with torch.no_grad(), Replace():
        for data, index in ((x, 4), (x, -5), (empty, -1), (x, -(1 << 63)), (x, (1 << 63) - 1)):
            with pytest.raises(IndexError, match="out of bounds for dimension 2"):
                data[:, :, index]
        for index in (1 << 70, 1 << 63, -(1 << 63) - 1):
            with pytest.raises(ValueError, match="Overflow when unpacking long long"):
                x[:, :, index]
        assert calls == []
        assert x[:, :, -1] is replacement
    assert calls == [(torch.ops.aten.select.int, (2, -1))]


@pytest.mark.parametrize("activation,mode,expected_dw", [
    ("leaf", "ordinary", 256), ("leaf", "grad", 128), ("leaf", "inputs", 128),
    ("leaf", "no_hook", 128), ("leaf", "prehook_only", 128),
    ("scaled", "ordinary", 512), ("scaled", "grad", 256),
    ("view", "ordinary", 256), ("view", "grad", 128),
])
def test_conv_freeze_after_forward(conv, activation, mode, expected_dw):
    base = torch.ones((2, 3, 8, 8), device="npu", requires_grad=True)
    x = base
    if activation == "scaled":
        x = base * 2
    elif activation == "view":
        x = base.transpose(2, 3)
    w = torch.ones((4, 3, 1, 1), device="npu", requires_grad=True)
    y = F.conv2d(x, w)
    base.requires_grad_(False)
    seen = []

    def replace(inputs, outputs):
        dx, dw, db = inputs
        assert db is None
        seen.append(dx)
        return dx, dw * 2 if dx is not None else dw, None

    hook = None
    if mode == "prehook_only":
        hook = y.grad_fn.register_prehook(lambda grads: grads)
    elif mode != "no_hook":
        hook = y.grad_fn.register_hook(replace)
    try:
        before = counts()
        if mode == "grad":
            dw, = torch.autograd.grad(y.sum(), (w,))
        else:
            y.sum().backward(inputs=(w,) if mode == "inputs" else None)
            dw = w.grad
        np.testing.assert_array_equal(host(dw), expected_dw)
        assert base.grad is None
        if mode == "ordinary":
            assert len(seen) == 1
            np.testing.assert_array_equal(host(seen[0]), 4)
        elif mode in ("grad", "inputs"):
            assert seen == [None]
        else:
            assert not seen
        if conv:
            assert counts()[1] - before[1] == int(mode != "ordinary")
    finally:
        if hook is not None:
            hook.remove()


@pytest.mark.parametrize("case", ["frozen", "unrequested", "absent_bias", "cleared"])
def test_conv_rejects_reviving_none_before_next_hook(conv, case):
    x = torch.ones((2, 3, 8, 8), device="npu", requires_grad=case != "frozen")
    w = torch.ones((4, 3, 1, 1), device="npu", requires_grad=True)
    y = F.conv2d(x, w)
    calls = []

    def clear_dx(inputs, outputs):
        calls.append("clear")
        assert inputs[0] is not None
        return None, inputs[1], inputs[2]

    def invalid(inputs, outputs):
        calls.append("invalid")
        dx, dw, db = inputs
        if case == "absent_bias":
            assert db is None
            return dx, dw, torch.ones(4, device="npu")
        assert dx is None
        return torch.ones_like(x), dw, db

    node = y.grad_fn
    hooks = [node.register_hook(clear_dx)] if case == "cleared" else []
    hooks.append(node.register_hook(invalid))
    hooks.append(node.register_hook(lambda gi, go: calls.append("late")))
    try:
        with pytest.raises(RuntimeError, match="can't replace a None gradient with a non-None value"):
            if case == "unrequested":
                torch.autograd.grad(y.sum(), (w,))
            else:
                y.sum().backward()
        assert calls == (["clear", "invalid"] if case == "cleared" else ["invalid"])
    finally:
        for hook in hooks:
            hook.remove()


def test_conv_posthook_can_clear_and_scale(conv):
    x = torch.ones((2, 3, 8, 8), device="npu", requires_grad=True)
    w = torch.ones((4, 3, 1, 1), device="npu", requires_grad=True)
    y = F.conv2d(x, w)
    seen = []
    first = y.grad_fn.register_hook(lambda gi, go: (None, gi[1] * 2, None))
    last = y.grad_fn.register_hook(lambda gi, go: seen.append(gi))
    try:
        y.sum().backward()
        assert len(seen) == 1 and seen[0][0] is None and seen[0][2] is None
        assert x.grad is None
        np.testing.assert_array_equal(host(w.grad), 256)
    finally:
        first.remove()
        last.remove()


@pytest.mark.parametrize("requested", ["w", "x", "xw"])
def test_selective_conv_and_retained_graph(conv, requested):
    x = torch.ones((2, 3, 8, 8), device="npu", requires_grad=True)
    w = torch.ones((4, 3, 1, 1), device="npu", requires_grad=True)
    b = torch.zeros(4, device="npu", requires_grad=True)
    y = F.conv2d(x, w, b)
    seen = []
    hook = y.grad_fn.register_hook(lambda inputs, outputs: seen.append(inputs))
    try:
        loss = y.sum()
        for keys in (requested, "x", "w", "xw"):
            before = counts()
            inputs = tuple({"x": x, "w": w}[key] for key in keys)
            grads = torch.autograd.grad(loss, inputs, retain_graph=True)
            for key, grad in zip(keys, grads):
                np.testing.assert_array_equal(host(grad), 4 if key == "x" else 128)
            assert len(seen) == 1
            dx, dw, db = seen.pop()
            assert (dx is None) == ("x" not in keys)
            assert (dw is None) == ("w" not in keys)
            assert db is None
            if conv:
                assert counts()[1] - before[1] == int("x" not in keys)
    finally:
        hook.remove()


def test_reversible_freeze_and_prehook(conv):
    x = torch.ones((2, 3, 8, 8), device="npu", requires_grad=True)
    w = torch.ones((4, 3, 1, 1), device="npu", requires_grad=True)
    x.requires_grad_(False)
    y = F.conv2d(x, w)
    x.requires_grad_(True)
    seen = []
    pre = y.grad_fn.register_prehook(lambda grads: (grads[0] * 3,))
    post = y.grad_fn.register_hook(lambda inputs, outputs: seen.append(inputs))
    try:
        before = counts()
        y.sum().backward()
        np.testing.assert_array_equal(host(w.grad), 384)
        assert x.grad is None
        assert len(seen) == 1
        dx, dw, db = seen[0]
        assert dx is None and db is None
        np.testing.assert_array_equal(host(dw), 384)
        if conv:
            assert counts()[1] == before[1] + 1
    finally:
        pre.remove()
        post.remove()
    F.conv2d(x, w).sum().backward()
    np.testing.assert_array_equal(host(x.grad), 4)


@pytest.mark.parametrize("groups,dilation", [(2, 1), (4, 1), (1, 2)])
def test_grouped_and_dilated_conv(conv, groups, dilation):
    x = torch.ones((2, 4, 9, 9), device="npu", requires_grad=True)
    w = torch.ones((4, 4 // groups, 3, 3), device="npu", requires_grad=True)
    z = x * 2
    z.retain_grad()
    out = F.conv2d(z, w, groups=groups, dilation=dilation)
    out.sum().backward()
    side = 9 - 2 * dilation
    dx = np.zeros((9, 9), dtype="f")
    for i in range(0, 3 * dilation, dilation):
        for j in range(0, 3 * dilation, dilation):
            dx[i:i + side, j:j + side] += 4 // groups
    np.testing.assert_array_equal(host(out), 18 * (4 // groups))
    np.testing.assert_array_equal(host(w.grad), 4 * side * side)
    np.testing.assert_array_equal(host(z.grad), np.broadcast_to(dx, tuple(x.shape)))
    np.testing.assert_array_equal(host(x.grad), 2 * host(z.grad))


def test_bias_only_grad(conv):
    x = torch.ones((2, 3, 8, 8), device="npu")
    w = torch.ones((4, 3, 1, 1), device="npu")
    b = torch.zeros(4, device="npu", requires_grad=True)
    y = F.conv2d(x, w, b)
    seen = []
    hook = y.grad_fn.register_hook(lambda inputs, outputs: seen.append(inputs))
    try:
        y.sum().backward()
    finally:
        hook.remove()
    dx, dw, db = seen[0]
    assert dx is None and dw is None
    np.testing.assert_array_equal(host(db), 128)
    np.testing.assert_array_equal(host(b.grad), 128)


def test_conv_second_derivative_error(conv):
    x = torch.ones((2, 3, 8, 8), device="npu", requires_grad=True)
    w = torch.ones((4, 3, 1, 1), device="npu", requires_grad=True)
    y = F.conv2d(x, w)
    dw, = torch.autograd.grad(y.sum(), (w,), create_graph=True)
    with pytest.raises(RuntimeError, match="does not support second-order gradients"):
        torch.autograd.grad(dw.sum(), (x,))


@pytest.mark.parametrize("stats", ["half", "float", "strided"])
def test_bn_stats_and_zero_variance(acl, stats):
    x = torch.ones((8, 16, 80, 80), dtype=torch.float16, device="npu")
    weight = torch.ones(16, dtype=torch.float16, device="npu")
    bias = torch.zeros_like(weight)
    dtype = torch.float32 if stats == "float" else torch.float16
    mean = torch.zeros(16, dtype=dtype, device="npu")
    var = torch.zeros_like(mean)
    if stats == "strided":
        mean = torch.zeros((16, 2), dtype=dtype, device="npu")[:, 0]
        var = torch.zeros((16, 2), dtype=dtype, device="npu")[:, 1]
        assert not mean.is_contiguous() and not var.is_contiguous()
    before = counts()
    with torch.no_grad():
        out = F.batch_norm(x, mean, var, weight, bias, eps=0.25)
    np.testing.assert_array_equal(host(out), 2)
    if acl:
        assert counts()[0] - before[0] == int(stats == "half")


def test_bn_mode_transitions(acl, monkeypatch):
    # Do not leave this test's training buffers in the process-wide cache.
    from jittor.backends.acl.kernels import normalization
    monkeypatch.setattr(normalization, "_BN_DUMMY_STATS_CACHE", {})
    x = torch.ones((8, 32, 32, 32), device="npu", dtype=torch.float16)
    layer = torch.nn.BatchNorm2d(32, momentum=0.0, eps=0.25).to(device="npu", dtype=x.dtype)
    for training, grad in [(False, False), (True, False), (False, True), (False, False)]:
        layer.train(training)
        before = counts()
        with torch.set_grad_enabled(grad):
            out = layer(x)
        np.testing.assert_allclose(host(out), 0 if training else 1 / np.sqrt(1.25), atol=1e-3)
        if acl:
            assert counts()[0] - before[0] == int(not training and not grad)


def test_bn_without_affine(acl):
    layer = torch.nn.BatchNorm2d(16, affine=False, eps=0.25).to(
        device="npu", dtype=torch.float16).eval()
    x = torch.ones((8, 16, 80, 80), dtype=torch.float16, device="npu")
    before = counts()
    with torch.no_grad():
        np.testing.assert_allclose(host(layer(x)), 1 / np.sqrt(1.25), atol=1e-3)
    assert counts()[0] == before[0]


@pytest.mark.parametrize("shape", [(8, 0, 32, 32), (8, 16, 0, 32), (8, 16, 32, 0)])
def test_bn_empty_channels_or_spatial(acl, shape):
    layer = torch.nn.BatchNorm2d(shape[1]).to(device="npu", dtype=torch.float16).eval()
    before = counts()
    with torch.no_grad():
        out = layer(torch.empty(shape, device="npu", dtype=torch.float16))
    assert tuple(out.shape) == shape and out.device.type == "npu"
    assert counts()[0] == before[0]
