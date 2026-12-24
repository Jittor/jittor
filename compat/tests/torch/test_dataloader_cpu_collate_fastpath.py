"""CPU collation owns its batch and preserves device, graph and dtype semantics."""
import gc
import os
import socket
from unittest.mock import patch

import numpy as np
import pytest

import jittor as jt
import torch
from torch.utils.data import DataLoader, default_collate, get_worker_info
from torch.utils.data._utils.collate import collate_tensor_fn, default_collate_fn_map


_DTYPES = ("float16", "float32", "float64", "int8", "uint8", "int16", "int32",
           "int64", "bool", "complex64", "complex128", "uint16", "uint32", "uint64")


def _row(name, i):
    value = 2**40 + i if name == "int64" else i
    if name.startswith("complex"):
        value += 3j
    return np.array([value, value + 1], dtype=name)


def _assert_cpu(result, expected):
    assert type(result) is torch.Tensor
    assert result.device.type == "cpu"
    assert result.requires_grad is False and result.is_leaf is True
    assert tuple(result.shape) == expected.shape
    assert result.dtype == getattr(torch, expected.dtype.name)
    np.testing.assert_array_equal(result.numpy(), expected)


@pytest.mark.parametrize("name", _DTYPES)
@pytest.mark.parametrize("tensor", [False, True])
def test_cpu_collate_dtype_and_storage(name, tensor):
    rows = [_row(name, i) for i in range(3)]
    expected = np.stack(rows)
    if tensor:
        rows = [torch.from_numpy(x) for x in rows]
        jt.sync(rows)
    with patch.object(jt, "from_dlpack", wraps=jt.from_dlpack) as transfer:
        out = collate_tensor_fn(rows) if tensor else default_collate(rows)
        if name != "bool" and hasattr(np.ndarray, "__dlpack__"):
            transfer.assert_called_once()
            assert transfer.call_args.kwargs == {"copy": False}
            assert np.shares_memory(transfer.call_args.args[0], np.from_dlpack(out))
    del transfer
    _assert_cpu(out, expected)
    _assert_cpu(next(iter(DataLoader(rows, batch_size=3))), expected)


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("shape", [(), (0,), (0, 4)])
def test_empty_and_scalar_samples(tensor, shape):
    rows = [np.full(shape, i, dtype=np.float32) for i in range(3)]
    expected = np.stack(rows)
    if tensor:
        rows = [torch.from_numpy(x) for x in rows]
        jt.sync(rows)
    _assert_cpu(default_collate(rows), expected)


@pytest.mark.parametrize("tensor", [False, True])
def test_batch_storage_survives_gc_and_isolated_mutation(tensor):
    rows = [_row("float32", i) for i in range(3)]
    expected = np.stack(rows)
    if tensor:
        rows = [torch.from_numpy(x) for x in rows]
        jt.sync(rows)
    out = default_collate(rows)
    rows[0][0] = 90
    _assert_cpu(out, expected)
    out[1, 0] = 99
    expected[1, 0] = 99
    np.testing.assert_array_equal(rows[1].numpy() if tensor else rows[1], [1, 2])
    del rows
    gc.collect()
    _assert_cpu(out, expected)


class _Samples(torch.utils.data.Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, i):
        worker = get_worker_info()
        result = {"worker": worker.id if worker else -1, "scalar": np.float32(i)}
        for name in _DTYPES:
            row = _row(name, i)
            result[name] = (row, torch.from_numpy(row).sync())
        return result


@pytest.mark.parametrize("workers", [0, 2])
def test_nested_loader_batches(workers):
    if workers and (not hasattr(os, "memfd_create") or not hasattr(socket, "SOCK_SEQPACKET")):
        pytest.skip("CPU process transport requires os.memfd_create and socket.SOCK_SEQPACKET")
    batches = list(DataLoader(_Samples(), batch_size=2, num_workers=workers))
    assert len(batches) == 3
    seen = set()
    for start, batch in zip(range(0, 6, 2), batches):
        seen.update(batch["worker"].numpy().tolist())
        _assert_cpu(batch["scalar"], np.arange(start, start + 2, dtype=np.float32))
        for name in _DTYPES:
            expected = np.stack([_row(name, i) for i in (start, start + 1)])
            for result in batch[name]:
                _assert_cpu(result, expected)
    assert seen == ({0, 1} if workers else {-1})


def test_collate_override_precedes_fast_paths(monkeypatch):
    def custom(batch, *, collate_fn_map):
        assert collate_fn_map is default_collate_fn_map
        return len(batch)

    for cls, row in [(np.ndarray, _row("int64", 0)), (torch.Tensor, torch.ones(2))]:
        monkeypatch.setitem(default_collate_fn_map, cls, custom)
        assert default_collate([row, row]) == 2
        assert list(DataLoader([row] * 3, batch_size=2)) == [2, 1]


def test_numpy_fallbacks():
    class Subarray(np.ndarray):
        pass

    x = np.arange(8, dtype="f")
    read_only = x.copy()
    read_only.setflags(write=False)
    for row in (x.astype(">f4"), read_only, x[::2], x.view(Subarray)):
        with patch.object(jt, "from_dlpack", wraps=jt.from_dlpack) as transfer:
            out = default_collate([row, row])
            transfer.assert_not_called()
        _assert_cpu(out, np.stack([row, row]))


def test_tensor_fallbacks():
    class Subtensor(torch.Tensor):
        pass

    x = torch.from_numpy(np.arange(6, dtype="f").reshape(2, 3))
    sub = torch.Tensor._make_subclass(Subtensor, x, False)
    other_batches = ([x], [sub, sub], [x, sub], [x.t().sync()] * 2,
                     [x.bfloat16().sync()] * 2, [x, x.double().sync()])
    lazy = x + 1
    assert not lazy.is_finished
    for batch in ([x, lazy], *other_batches):
        with patch.object(jt, "stack", wraps=jt.stack) as stack:
            result = collate_tensor_fn(batch)
            stack.assert_called_once()
        np.testing.assert_array_equal(result.float().numpy(),
                                      np.stack([v.float().numpy() for v in batch]))
    with patch.object(jt, "stack", wraps=jt.stack) as stack, pytest.raises((RuntimeError, ValueError)):
        default_collate([x, x.reshape(6).sync()])
    stack.assert_called_once()


@pytest.mark.parametrize("guard", ["keep_graph", "graph_capture_active", "_state_capture_active"])
def test_capture_disables_both_paths(guard):
    row = _row("float32", 0)
    value = torch.from_numpy(row).sync()
    scope = (jt.flag_scope(keep_graph=1) if guard == "keep_graph"
             else patch.object(jt.core, guard, return_value=True))
    with scope, patch.object(jt, "from_dlpack", wraps=jt.from_dlpack) as transfer, \
            patch.object(jt, "stack", wraps=jt.stack) as stack:
        default_collate([row, row])
        default_collate([value, value])
        transfer.assert_not_called()
        stack.assert_called_once()


@pytest.mark.parametrize("loader", [False, True])
def test_gradients_survive_collation(loader):
    rows = [torch.tensor([1., 2.], requires_grad=True).sync() for _ in range(2)]
    out = next(iter(DataLoader(rows, batch_size=2))) if loader else default_collate(rows)
    assert out.requires_grad
    (out * out).sum().backward()
    for row in rows:
        np.testing.assert_array_equal(row.grad.numpy(), [2., 4.])


@pytest.mark.skipif(not jt.has_cuda, reason="requires CUDA")
def test_cuda_placement_and_tensor_fallback():
    rows = [_row("float32", i) for i in range(2)]
    expected = np.stack(rows)
    original = torch.get_default_device()
    use_cuda = jt.flags.use_cuda
    try:
        with torch.device("cuda"):
            assert default_collate(rows).device.type == "cuda"
        torch.set_default_device("cuda")
        assert default_collate(rows).device.type == "cuda"
    finally:
        torch.set_default_device(original)
        jt.flags.use_cuda = use_cuda
    tensors = [torch.tensor(x, device="cuda").sync() for x in rows]
    with patch.object(jt, "stack", wraps=jt.stack) as stack:
        out = default_collate(tensors)
        stack.assert_called_once()
    assert out.device.type == "cuda"
    np.testing.assert_array_equal(out.cpu().numpy(), expected)


@pytest.mark.skipif(not hasattr(np.ndarray, "__dlpack__"), reason="requires NumPy DLPack")
def test_native_vars_and_large_sample_threshold():
    row = _row("int64", 1)
    value = jt.from_dlpack(row, copy=False).stop_grad()
    with patch.object(jt, "stack", wraps=jt.stack) as stack:
        _assert_cpu(collate_tensor_fn([value, value]), np.stack([row, row]))
        stack.assert_not_called()
        big = torch.from_numpy(np.ones((3, 224, 224), dtype="f"))
        collate_tensor_fn([big, big])
        stack.assert_called_once()


def test_explicit_cpu_context_keeps_regular_dispatch():
    row = _row("float32", 0)
    tensor = torch.from_numpy(row).sync()
    with torch.device("cpu"), patch.object(jt, "from_dlpack", wraps=jt.from_dlpack) as transfer:
        for x in (row, tensor):
            _assert_cpu(default_collate([x, x]), np.stack([row, row]))
        transfer.assert_not_called()


@pytest.mark.skipif(not hasattr(np.ndarray, "__dlpack__"), reason="requires NumPy DLPack")
def test_large_batch_retains_runtime_allocated_output():
    row = torch.from_numpy(np.arange(65537, dtype=np.float32)).sync()
    with patch.object(jt, "stack", wraps=jt.stack) as stack:
        out = default_collate([row] * 128)
        stack.assert_not_called()
    del row
    gc.collect()
    assert tuple(out.shape) == (128, 65537)
    assert out.device.type == "cpu" and out.is_leaf and not out.requires_grad
    np.testing.assert_array_equal(out.numpy()[:, -1], np.full(128, 65536, dtype=np.float32))


@pytest.mark.skipif(not hasattr(np.ndarray, "__dlpack__"), reason="requires NumPy DLPack")
def test_offset_backed_contiguous_slices_small_and_large():
    base = torch.arange(10, dtype=torch.float32).sync()
    sliced = base[2:6]
    assert sliced._storage_is_contiguous() and sliced.storage_offset() == 2
    with patch.object(jt, "stack", wraps=jt.stack) as stack:
        out = collate_tensor_fn([sliced, sliced])
        stack.assert_not_called()
    assert tuple(out.shape) == (2, 4)
    np.testing.assert_array_equal(out.numpy(), np.tile(np.arange(2, 6, dtype=np.float32), (2, 1)))

    # Large offset-backed slice (B=128 enters the large-batch CPU allocator path)
    big_base = torch.arange(65540, dtype=torch.float32).sync()
    big_slice = big_base[3:]
    assert big_slice._storage_is_contiguous() and big_slice.storage_offset() == 3
    with patch.object(jt, "stack", wraps=jt.stack) as stack:
        big_out = collate_tensor_fn([big_slice] * 128)
        stack.assert_not_called()
    assert tuple(big_out.shape) == (128, 65537)
    np.testing.assert_array_equal(big_out.numpy()[:, 0], np.full(128, 3.0, dtype=np.float32))
    np.testing.assert_array_equal(big_out.numpy()[:, -1], np.full(128, 65539.0, dtype=np.float32))
