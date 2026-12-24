"""Tensor.chunk uses native views and retains the method's list contract."""

import numpy as np
import pytest

import jittor as jt
import torch
from _helpers.capability import require_accelerator


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    with jt.flag_scope(use_cuda=int(request.param == "cuda"), backend_fallback="error"):
        yield request.param


def test_chunk_dispatch_and_wrapper_fallback(device, monkeypatch):
    x = torch.ones((2, 6), device=device)
    x.sync()
    slices = []
    original = torch.Tensor.__getitem__

    def track(tensor, key):
        slices.append(key)
        return original(tensor, key)

    monkeypatch.setattr(torch.Tensor, "__getitem__", track)
    with torch.no_grad():
        parts = x.chunk(chunks=2, dim=-1)
        assert type(parts) is list and len(parts) == 2
        assert not slices
        assert all(p.is_finished and p._is_view() for p in parts)
        # Even an empty metadata mapping blocks the direct physical view.
        monkeypatch.setattr(x, "_torch_wrapper_meta", {}, raising=False)
        wrapped_parts = x.chunk(2, -1)
        assert slices == [(slice(None), slice(0, 3)), (slice(None), slice(3, 6))]
        assert type(wrapped_parts) is list and len(wrapped_parts) == 2


def test_chunk_uses_wrapper_logical_shape(device):
    class Wrapped(torch.Tensor):
        @classmethod
        def __torch_dispatch__(cls, func, types, args, kwargs):
            assert func is torch.ops.aten.slice.Tensor
            x, axis, start, end, step = args
            shape = list(x.shape)
            shape[axis] = len(range(start, end, step))
            return torch.Tensor._make_wrapper_subclass(cls, shape, device=x.device)

    x = torch.Tensor._make_wrapper_subclass(Wrapped, (2, 7), device=device)
    parts = x.chunk(3, dim=-1)
    assert type(parts) is list and all(type(p) is Wrapped for p in parts)
    assert [tuple(p.shape) for p in parts] == [(2, 3), (2, 3), (2, 1)]


@pytest.mark.parametrize("layout", ["dense", "transpose", "offset", "stepped"])
def test_chunk_strides_offsets_and_writes(device, layout):
    values = np.arange(80, dtype=np.float32).reshape(8, 10)
    with torch.no_grad():
        base = torch.tensor(values.copy(), device=device)
        base.sync()
        x, expected = base, values
        if layout == "transpose":
            x, expected = base.transpose(0, 1), values.T
        elif layout == "offset":
            x, expected = base[1:, 1:8], values[1:, 1:8]
        elif layout == "stepped":
            x, expected = base[1:, 1::2], values[1:, 1::2]
        x.sync()
        parts = x.chunk(3, dim=-1)
        assert type(parts) is list and len(parts) == 3
        width = (expected.shape[1] + 2) // 3
        for i, part in enumerate(parts):
            assert part.device.type == device and part.dtype == x.dtype
            assert part._is_view() and part.stride() == x.stride()
            assert part.storage_offset() == x.storage_offset() + i * width * x.stride(1)
            np.testing.assert_array_equal(part.numpy(), expected[:, i * width:(i + 1) * width])
        before = base._version
        parts[1].fill_(-9)
        expected[:, width:2 * width] = -9
        assert all(t._version == before + 1 for t in [base, x, *parts])
        np.testing.assert_array_equal(base.numpy(), values)


@pytest.mark.parametrize("length,count,sizes", [
    (10, 4, [3, 3, 3, 1]), (6, 4, [2, 2, 2]), (2, 5, [1, 1]),
    (0, 3, [0, 0, 0]), (5, 1, [5]), (65, 65, [1] * 65),
])
def test_chunk_extent_boundaries(device, length, count, sizes):
    x = torch.empty((length, 2), device=device)
    parts = x.chunk(count)
    assert type(parts) is list
    assert [tuple(p.shape) for p in parts] == [(n, 2) for n in sizes]
    assert all(p._is_view() and p.device.type == device for p in parts)


def test_chunk_errors(device):
    x = torch.empty((5, 2), device=device)
    for chunks in (0, -1, -7):
        with pytest.raises(RuntimeError, match="greater than 0"):
            x.chunk(chunks)
        with pytest.raises(RuntimeError, match="greater than 0"):
            torch.empty((0,), device=device).chunk(chunks)
    for dim in (-3, 2):
        with pytest.raises(IndexError, match="Dimension out of range"):
            x.chunk(2, dim)
    with pytest.raises(RuntimeError, match="at least a 1-dimensional"):
        torch.empty((), device=device).chunk(2)


def test_meta_chunk_layout():
    parts = torch.empty((3, 7), device="meta").chunk(3, dim=-1)
    assert type(parts) is list and all(t.is_meta for t in parts)
    assert [tuple(t.shape) for t in parts] == [(3, 3), (3, 3), (3, 1)]
    assert [t.storage_offset() for t in parts] == [0, 3, 6]
    assert all(t.stride() == (7, 1) for t in parts)


def test_chunk_subclass_slicing(device):
    calls = []

    class Derived(torch.Tensor):
        def __getitem__(self, key):
            calls.append(key)
            return super().__getitem__(key)

    x = torch.ones((2, 6), device=device).as_subclass(Derived)
    x.sync()
    with torch.no_grad():
        parts = x.chunk(2, -1)
    assert type(parts) is list and len(calls) == len(parts) == 2
    assert all(type(p) is Derived for p in parts)


@pytest.mark.parametrize("keep_graph", [0, 1])
def test_chunk_forward_and_backward(device, keep_graph):
    data = np.arange(21, dtype=np.float32).reshape(7, 3)
    with jt.flag_scope(keep_graph=keep_graph):
        x = torch.tensor(data, requires_grad=True, device=device)
        parts = x.transpose(0, 1).chunk(3, -1)
        assert all(p.requires_grad and p._is_view() for p in parts)
        loss = sum((i + 1) * (p * p).sum() for i, p in enumerate(parts))
        weights = np.array([1, 1, 1, 2, 2, 2, 3])[:, None]
        assert loss.item() == (weights * data ** 2).sum()
        loss.backward()
        assert x.grad.device.type == device
        np.testing.assert_array_equal(x.grad.numpy(), 2 * weights * data)


def test_chunk_no_grad_preserves_leaf_alias(device):
    x = torch.ones((2, 6), device=device, requires_grad=True)
    x.sync()
    with torch.no_grad():
        left, right = x.chunk(2, -1)
        assert left.requires_grad and right.requires_grad
        right.fill_(3)
        assert left._version == right._version == x._version == 1
    (x * x).sum().backward()
    np.testing.assert_array_equal(x.grad.numpy(), [[2, 2, 2, 6, 6, 6]] * 2)


def test_chunk_saved_view_version(device):
    x = torch.ones((3, 8), device=device, requires_grad=True)
    x.sync()
    first, second = x.chunk(2, -1)
    with pytest.raises(RuntimeError, match="view.*leaf"):
        first.add_(1)
    loss = (first * first).sum()
    with torch.no_grad():
        second.add_(1)
    assert first._version == second._version == x._version == 1
    with pytest.raises(RuntimeError, match="inplace operation"):
        loss.backward()


@pytest.mark.parametrize("mode", ["step", "graph"])
def test_chunk_replay_reads_new_values(device, mode):
    class Pair(torch.nn.Module):
        def forward(self, x):
            a, b = x.chunk(2, dim=-1)
            return a * 2 + b

    with torch.no_grad(), jt.flag_scope(auto_graph_replay=0):
        module = Pair().eval()
        run = jt.capture_step(module, record=False) if mode == "step" else jt.graph_replay(module)
        for i in range(5):
            data = np.arange(16, dtype=np.float32).reshape(2, 8) + i
            x = torch.tensor(data, device=device)
            x.sync()
            result = run(x)
            assert result.device.type == device
            np.testing.assert_array_equal(result.numpy(), 2 * data[:, :4] + data[:, 4:])
        assert run.stats["replayed"] >= 2, run.refused
