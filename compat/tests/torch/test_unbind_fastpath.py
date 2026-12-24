"""Torch unbind dispatch, shared storage and autograd on CPU and CUDA."""

import numpy as np
import pytest
import torch

import jittor as jt
from jittor.compat.torch.installers.tensor.shape_api import _torch_unbind


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


def array(x):
    return x.detach().cpu().numpy()


@pytest.mark.parametrize("rank", [1, 2, 3, 4])
@pytest.mark.parametrize("length", [0, 1, 3, 8])
def test_unbind_axes(device, rank, length):
    for axis in range(rank):
        shape = [2] * rank
        shape[axis] = length
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        x = torch.tensor(data, device=device).sync()
        for parts in (torch.unbind(x, dim=axis), x.unbind(axis - rank)):
            assert type(parts) is tuple and len(parts) == length
            for i, part in enumerate(parts):
                assert part.device.type == device
                assert part._base is x and part._view_base_object() is x
                assert tuple(part.shape) == tuple(shape[:axis] + shape[axis + 1:])
                assert tuple(part.stride()) == x.stride()[:axis] + x.stride()[axis + 1:]
                assert part._storage_address == x._storage_address + i * x.stride(axis) * x.element_size()
                np.testing.assert_array_equal(array(part), data.take(i, axis=axis))


@pytest.mark.parametrize("functional", [True, False])
@pytest.mark.parametrize("layout", ["contiguous", "transpose", "stride", "scalar"])
def test_unbind_writeback(device, functional, layout):
    data = np.arange(48, dtype=np.float32).reshape(4, 12)
    base = torch.tensor(data.copy(), device=device).sync()
    with torch.no_grad():
        x, expected = base, data
        if layout == "transpose":
            x, expected = x.transpose(0, 1), data.T
        elif layout == "stride":
            x, expected = x[:, 1::3], data[:, 1::3]
        elif layout == "scalar":
            x, expected = x[1], data[1]
        x.sync()
        parts = torch.unbind(x, -1) if functional else x.unbind(dim=-1)
        for i, part in enumerate(parts):
            assert part._base is base
            assert part._storage_address == x._storage_address + i * x.stride(-1) * x.element_size()
            assert tuple(part.stride()) == tuple(x.stride())[:-1]
        before = base._version
        parts[0].add_(1)
        expected[..., 0] += 1
        assert base._version > before
        assert parts[-1]._version == base._version
        np.testing.assert_array_equal(array(base), data)
        np.testing.assert_array_equal(array(parts[0]), expected[..., 0])


@pytest.mark.parametrize("functional", [True, False])
@pytest.mark.parametrize("partial", [True, False])
def test_unbind_gradients(device, functional, partial):
    data = np.arange(24, dtype=np.float32).reshape(4, 6)
    base = torch.tensor(data, device=device, requires_grad=True)
    x = base[:, 1::2].transpose(0, 1)
    parts = torch.unbind(x, dim=0) if functional else x.unbind(-2)
    reference = _torch_unbind(x, 0)
    for i, (part, ref) in enumerate(zip(parts, reference)):
        assert part.requires_grad and part.grad_fn.name == ref.grad_fn.name
        assert part._base is ref._base is base
        assert part.device.type == device
        np.testing.assert_array_equal(array(part), data[:, 2 * i + 1])
    weights = np.zeros_like(data)
    indices = [1] if partial else range(3)
    for i in indices:
        weights[:, 2 * i + 1] = i + 1
    loss = sum((parts[i] * parts[i]).sum() * (i + 1) for i in indices)
    first, = torch.autograd.grad(loss, base, create_graph=True, retain_graph=True)
    second, = torch.autograd.grad(first.sum(), base)
    assert first.device.type == second.device.type == device
    np.testing.assert_array_equal(array(first), 2 * data * weights)
    np.testing.assert_array_equal(array(second), 2 * weights)


def test_unbind_parameter_and_saved_version(device):
    x = torch.nn.Parameter(torch.ones(2, 3, device=device)).sync()
    y = x.unbind(1)[1]
    assert type(y) is torch.Tensor and y._base is x
    loss = (y * y).sum()
    with torch.no_grad():
        view = torch.unbind(x)[0]
        assert view._base is x and view.grad_fn is None
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        loss.backward()


def test_unbind_fallbacks(device):
    x = torch.ones(2, 3, device=device)
    for dim in (-3, 2, 2**80):
        with pytest.raises(IndexError):
            x.unbind(dim)
        with pytest.raises(IndexError):
            torch.unbind(x, dim=dim)
    with pytest.raises(IndexError):
        torch.unbind(torch.tensor(1., device=device))
    with pytest.raises(TypeError):
        torch.unbind(x, axis=0)
    with pytest.raises(TypeError):
        x.unbind(0, dim=1)
    assert len(torch.unbind(input=x, dim=np.int64(-1))) == 3

    # A sentinel fallback makes guard coverage independent of what a wrapper
    # implements for indexing. Both plain dispatch paths must bypass it.
    def fallback(*args, **kwargs):
        return NotImplemented

    fast = jt.core._make_fast_unbind(fallback, torch.Tensor, None)
    assert len(fast(x)) == 2
    assert fast(x, dim=2) is NotImplemented
    assert fast(x, axis=0) is NotImplemented
    assert fast(x, np.int64(0)) is NotImplemented
    assert fast(torch.empty(2, 3, device="meta")) is NotImplemented
    nested = torch.nested.nested_tensor([x, x])
    assert fast(nested) is NotImplemented
    assert len(torch.unbind(nested)) == 2

    class Subclass(torch.Tensor):
        pass

    assert fast(x.as_subclass(Subclass)) is NotImplemented
    assert fast(torch.empty(4097, device=device)) is NotImplemented
    x._torch_wrapper_meta = object()
    assert fast(x) is NotImplemented


def test_unbind_pending_and_broadcast_views(device):
    data = np.arange(12, dtype=np.float32).reshape(2, 1, 6)
    base = torch.tensor(data, device=device).sync()
    with torch.no_grad():
        pending = base + 2
        parts = pending.unbind(2)
        assert parts[4]._base is pending
        np.testing.assert_array_equal(array(parts[4]), data[..., 4] + 2)
        expanded = base.expand(2, 3, 6).sync()
        views = torch.unbind(expanded, 1)
        for part in views:
            assert part._base is base
            assert part._storage_address == base._storage_address
            np.testing.assert_array_equal(array(part), data[:, 0])


def test_unbind_training_dispatch(device):
    calls = []

    def split(input, length, axis):
        calls.append((length, axis))
        return torch.split(input, [1] * length, dim=axis)

    fast = jt.core._make_fast_unbind(lambda *args: NotImplemented, torch.Tensor, split)
    x = torch.nn.Parameter(torch.ones(2, 3, 4, device=device))
    parts = fast(x, -2)
    assert calls == [(3, 1)]
    assert all(y._base is x and y.grad_fn is not None for y in parts)
    with torch.no_grad():
        assert len(fast(x, 1)) == 3
    assert calls == [(3, 1)]


@pytest.mark.parametrize("functional", [True, False])
def test_unbind_cpu_grad_with_cuda_default(functional):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        x = torch.ones(2, 3, 4, device="cpu", requires_grad=True)
        parts = torch.unbind(x, dim=1) if functional else x.unbind(1)
        assert len(parts) == 3
        assert all(y.device.type == "cpu" and y.requires_grad for y in parts)
        sum((i + 1) * y.sum() for i, y in enumerate(parts)).backward()
        assert x.grad.device.type == "cpu"
        np.testing.assert_array_equal(array(x.grad), np.broadcast_to(
            np.arange(1, 4).reshape(1, 3, 1), (2, 3, 4)))


def test_unbind_missing_split_falls_back_for_grad(device):
    x = torch.ones(2, 3, device=device, requires_grad=True)
    sentinel = object()

    def fallback(input, dim):
        assert input is x and dim == -1
        return sentinel

    fast = jt.core._make_fast_unbind(fallback, torch.Tensor, None)
    assert fast(x, dim=-1) is sentinel


@pytest.mark.parametrize("which", ["fallback", "type", "non_type", "split"])
def test_unbind_factory_rejects_invalid_arguments(which):
    args = [_torch_unbind, torch.Tensor, None]
    index, invalid = {"fallback": (0, None), "type": (1, int),
                      "non_type": (1, object()), "split": (2, 1)}[which]
    args[index] = invalid
    with pytest.raises(TypeError):
        jt.core._make_fast_unbind(*args)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float64])
@pytest.mark.parametrize("finished", [False, True])
def test_unbind_scalar_promotion(device, dtype, finished):
    with torch.no_grad():
        x = torch.tensor([1., 2.], dtype=dtype, device=device)
        x = x + x
        if finished:
            x.sync()
        assert bool(x.is_finished) == finished
        actual = torch.unbind(x)[1]
        reference = _torch_unbind(x)[1]
        values = torch.ones(3, dtype=torch.float32, device=device)
        assert tuple(actual.shape) == ()
        for result, expected in ((values + actual, values + reference),
                                 (actual + values, reference + values)):
            assert result.dtype == expected.dtype
            np.testing.assert_array_equal(array(result), array(expected))


def test_unbind_respects_index_dispatch(device, monkeypatch):
    from jittor.ops import indexing

    x = torch.ones(2, 3, device=device).sync()
    original = indexing.try_dispatch
    seen = []

    def dispatch(name, *args, **kwargs):
        if name == "tensor.getitem" and args[0] is x:
            seen.append(args[1])
        return original(name, *args, **kwargs)

    monkeypatch.setattr(indexing, "try_dispatch", dispatch)
    with torch.no_grad():
        x.unbind(dim=1)
    assert seen == [(slice(None), i) for i in range(3)]


@pytest.mark.parametrize("fail", [False, True])
def test_unbind_lazy_split_provider(device, monkeypatch, fail):
    x = torch.ones(2, 2, device=device, requires_grad=True)
    events = []

    class Part:
        def squeeze(self, axis):
            events.append(("squeeze", axis))
            if fail:
                raise ValueError("first squeeze")
            return axis

    def split(input, lengths, dim):
        events.append("split")
        yield Part()
        if fail:
            raise RuntimeError("second yield")
        events.append("next")
        yield Part()

    monkeypatch.setattr(torch, "split", split)
    if fail:
        with pytest.raises(ValueError, match="first squeeze"):
            torch.unbind(x, 1)
        assert events == ["split", ("squeeze", 1)]
    else:
        assert torch.unbind(x, 1) == (1, 1)
        assert events == ["split", ("squeeze", 1), "next", ("squeeze", 1)]


@pytest.mark.parametrize("instance", [True, False])
def test_unbind_respects_squeeze_override(device, monkeypatch, instance):
    x = torch.ones(2, 3, device=device, requires_grad=True)
    parts = torch.split(x, [1, 1, 1], dim=1)
    monkeypatch.setattr(torch, "split", lambda *a, **kw: parts)
    if instance:
        parts[1].squeeze = lambda dim: ("instance", dim)
        result = x.unbind(1)
        assert result[1] == ("instance", 1)
        assert tuple(result[0].shape) == (2,)
    else:
        monkeypatch.setattr(torch.Tensor, "squeeze", lambda self, dim: ("class", dim))
        assert x.unbind(1) == (("class", 1),) * 3


def test_unbind_plain_training_bypasses_python_squeeze(device, monkeypatch):
    x = torch.ones(2, 3, 4, device=device, requires_grad=True).sync()
    # A noncontiguous split would enter the Python squeeze adapter.
    from jittor.compat.torch.context import get_install_context
    state = get_install_context(jt).state
    native = state["tensor_native_api"]
    calls = []
    squeeze = native["_native_squeeze"]

    def record(part, dim):
        calls.append(dim)
        return squeeze(part, dim)

    monkeypatch.setitem(state, "tensor_native_api", dict(native, _native_squeeze=record))
    _torch_unbind(x, 1)
    assert calls == [1, 1, 1]
    calls.clear()
    assert len(torch.unbind(x, 1)) == 3
    assert not calls


def test_unbind_offset_and_broadcast_strides(device):
    with torch.no_grad():
        base = torch.arange(60, dtype=torch.float32, device=device).reshape(5, 12).sync()
        x = base[1:, 2:11:2].transpose(0, 1).sync()
        for i, y in enumerate(x.unbind(1)):
            assert y.storage_offset() == 14 + 12 * i
            assert tuple(y.stride()) == (2,)
        expanded = base[:1].expand(3, 12).sync()
        for i, y in enumerate(expanded.unbind(1)):
            assert tuple(y.stride()) == (0,)
            assert y.storage_offset() == i


def test_unbind_unrecorded_trainable_view(device):
    x = torch.ones(2, 3, device=device, requires_grad=True).sync()
    with torch.no_grad():
        for y in torch.unbind(x, dim=1):
            assert y.requires_grad and y.is_leaf and y.grad_fn is None
            assert y._base is x


def test_unbind_nonaxis_empty_grad(device):
    x = torch.empty(2, 0, 3, device=device, requires_grad=True)
    parts = x.unbind(-1)
    assert len(parts) == 3
    assert all(tuple(y.shape) == (2, 0) and y.requires_grad for y in parts)
    parts[1].sum().backward()
    assert x.grad.device.type == device and tuple(x.grad.shape) == (2, 0, 3)


def test_unbind_cuda_with_cpu_default():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    with jt.flag_scope(use_cuda=0, backend_fallback="error"):
        x = torch.ones(2, 3, device="cuda", requires_grad=True).sync()
        parts = x.unbind(1)
        assert all(y.device.type == "cuda" and y.requires_grad for y in parts)
        with torch.no_grad():
            assert all(y.device.type == "cuda" for y in torch.unbind(x, 1))
        parts[1].sum().backward()
        assert x.grad.device.type == "cuda"
        np.testing.assert_array_equal(array(x.grad), [[0, 1, 0], [0, 1, 0]])
