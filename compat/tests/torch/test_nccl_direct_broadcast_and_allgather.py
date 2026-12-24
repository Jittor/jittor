"""Two-rank CUDA tests for direct NCCL broadcast and packed list all-gather."""
import os

import numpy as np
import pytest
import torch
import torch.distributed as dist

import jittor as jt
from jittor._runtime import forbid_backend_fallbacks


pytestmark = pytest.mark.skipif(
    os.environ.get("JT_NCCL_WORLD_SIZE") != "2", reason="requires two NCCL ranks")
_PACKED_DTYPES = ("float32", "float16", "bfloat16", "int64", "uint8")


@pytest.fixture
def collective(monkeypatch):
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    assert dist.get_backend() == "nccl" and dist.get_world_size() == 2
    # Validate dispatch as well as results. A copy through the graph can
    # preserve the pointer and values while allocating a full temporary.
    calls = []

    def observe(name):
        native = getattr(jt.compile_extern.nccl, name)

        def record(*args):
            used = native(*args)
            calls.append(used)
            return used

        monkeypatch.setattr(jt.compile_extern.nccl, name, record)

    observe("nccl_direct_broadcast")
    observe("nccl_direct_all_gather_packed")
    with jt.flag_scope(use_cuda=1), forbid_backend_fallbacks():
        yield dist.get_rank(), calls


def _values(x):
    return x.float().cpu().numpy()


def _check_work(work, async_op, value):
    if async_op:
        assert isinstance(work, dist.Work)
        assert work.wait() is value
    else:
        assert work is None


@pytest.mark.parametrize("dtype", _PACKED_DTYPES + ("float64", "int32", "bool"))
@pytest.mark.parametrize("src", [0, 1])
@pytest.mark.parametrize("async_op", [False, True])
def test_broadcast(collective, dtype, src, async_op):
    rank, calls = collective
    x = torch.tensor([rank, 1 - rank, rank], dtype=getattr(torch, dtype), device="cuda")
    ptr, version = x.data_ptr(), x._version
    _check_work(dist.broadcast(x, src=src, async_op=async_op), async_op, x)
    assert calls == [True]
    assert x.data_ptr() == ptr and x._version == version + 1
    np.testing.assert_array_equal(_values(x), [src, 1 - src, src])


@pytest.mark.parametrize("src", [0, 1])
@pytest.mark.parametrize("reader", [0, 1])
def test_broadcast_asymmetric_reader(collective, src, reader):
    rank, calls = collective
    x = torch.full((8,), float(rank + 2), device="cuda")
    x.sync()
    snap = x * 2 if rank == reader else None
    dist.broadcast(x, src)
    assert calls == [rank != reader]
    np.testing.assert_array_equal(_values(x), src + 2)
    if snap is not None:
        np.testing.assert_array_equal(_values(snap), 2 * (rank + 2))


def test_broadcast_strided(collective):
    rank, calls = collective
    buf = torch.full((8,), float(rank), device="cuda")
    x = buf[::2]
    dist.broadcast(x, src=1)
    assert calls == [False]
    np.testing.assert_array_equal(_values(x), 1)
    np.testing.assert_array_equal(_values(buf), [1, rank] * 4)


def test_broadcast_reordered_group(collective):
    rank, calls = collective
    group = dist.new_group(ranks=[1, 0], backend="nccl")
    assert tuple(group.ranks) == (1, 0)
    for kwargs, expected in [({"src": 0}, 0), ({"group_src": 0}, 1)]:
        x = torch.full((8,), float(rank), device="cuda")
        dist.broadcast(x, group=group, **kwargs)
        np.testing.assert_array_equal(_values(x), expected)
    assert calls == [True, True]
    with pytest.raises(ValueError, match="broadcast source rank is outside the process group"):
        dist.broadcast(x, group=group, src=2)
    with pytest.raises(IndexError, match="index out of range"):
        dist.broadcast(x, group=group, group_src=2)


def _parts(buf, layout):
    if layout == "chunk":
        return list(buf.chunk(2, dim=0))
    if layout == "unbind":
        return list(buf.unbind(0))
    n = buf.numel() // 2
    return [buf[:n], buf[n:]]


@pytest.mark.parametrize("dtype", _PACKED_DTYPES)
@pytest.mark.parametrize("layout", ["chunk", "unbind", "slice"])
@pytest.mark.parametrize("async_op", [False, True])
def test_packed_gather(collective, dtype, layout, async_op):
    rank, calls = collective
    options = dict(dtype=getattr(torch, dtype), device="cuda")
    buf = torch.zeros((2, 8) if layout == "unbind" else (16,), **options)
    out = _parts(buf, layout)
    x = torch.full((8,), rank + 1, **options)
    ptrs = [t.data_ptr() for t in out]
    versions = [t._version for t in [buf, *out]]
    _check_work(dist.all_gather(out, x, async_op=async_op), async_op, out)
    assert calls == [True]
    assert [t.data_ptr() for t in out] == ptrs
    assert [t._version for t in [buf, *out]] == [v + 1 for v in versions]
    np.testing.assert_array_equal(_values(buf).reshape(-1), [1] * 8 + [2] * 8)


@pytest.mark.parametrize("mode", ["inplace", "mixed0", "mixed1", "independent",
                                  "reverse", "strided", "overlap", "wrong_slot",
                                  "parent_reader", "slice_reader"])
def test_gather_layouts_and_readers(collective, mode):
    rank, calls = collective
    buf = torch.full((16,), float(rank + 5), device="cuda")
    x = torch.full((8,), float(rank + 5), device="cuda")
    out = list(buf.chunk(2))
    direct = mode in ("inplace", f"mixed{rank}")
    if mode == "inplace":
        x = out[rank]
    elif mode in ("independent", f"mixed{1 - rank}"):
        out = [torch.empty_like(x), torch.empty_like(x)]
    elif mode == "reverse":
        out.reverse()
    elif mode == "strided":
        out = [buf[::2], buf[1::2]]
    elif mode == "overlap":
        x = buf[4:12]
    elif mode == "wrong_slot":
        x = out[1 - rank]
    for t in [buf, x, *out]:
        t.sync()
    snap = None
    if mode == "parent_reader":
        snap = buf * 2
    elif mode == "slice_reader":
        snap = out[1 - rank] * 2
    # Independent buffers and reversed slices can be rejected at offset
    # zero in Python. Also exercise the native guard on those layouts.
    if mode in ("independent", "reverse", f"mixed{1 - rank}"):
        assert not jt.compile_extern.nccl.nccl_direct_all_gather_packed(out, x, 0, True)
        calls.clear()
    dist.all_gather(out, x)
    if direct:
        assert calls == [True]
    else:
        assert not any(calls)
    for i, t in enumerate(out):
        np.testing.assert_array_equal(_values(t), 5 + i)
    if snap is not None:
        np.testing.assert_array_equal(_values(snap), (rank + 5) * 2)


@pytest.mark.parametrize("gather", [False, True])
def test_no_extra_allocation(collective, gather):
    rank, calls = collective
    n = 16 * 1024 * 1024 // 4
    x = torch.full((n,), float(rank + 1), dtype=torch.float32, device="cuda")
    buf = torch.empty(2 * n, device="cuda") if gather else None
    out = list(buf.chunk(2)) if gather else None

    def run():
        if gather:
            dist.all_gather(out, x)
        else:
            dist.broadcast(x, src=1)
        jt.sync_all(True)

    run()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    run()
    assert torch.cuda.max_memory_allocated() == before
    assert calls == [True, True]
    if gather:
        assert out[0][0].item() == 1 and out[1][-1].item() == 2
    else:
        assert x[0].item() == 2 and x[-1].item() == 2
