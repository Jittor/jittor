"""Torch 2.11 CPU/Gloo contracts for work, reductions, P2P and roots."""

from datetime import timedelta
import multiprocessing
import socket

import pytest
import torch
import torch.distributed as dist


_TIMEOUT = timedelta(seconds=30)


def _check_errors():
    tensor = torch.ones(2)
    with pytest.raises(IndexError):
        dist.all_gather_object([], 0)
    with pytest.raises(IndexError):
        dist.barrier(device_ids=[])
    for op in (None, "sum", dist.ReduceOp.PREMUL_SUM):
        with pytest.raises(TypeError):
            dist.all_reduce(tensor, op=op)
    with pytest.raises(TypeError):
        dist.all_reduce([tensor])
    with pytest.raises(RuntimeError, match="non-integral"):
        dist.all_reduce(tensor, dist.ReduceOp.BAND)
    with pytest.raises(ValueError, match="Must specify"):
        dist.broadcast(tensor, src=None)
    for fn, value in ((dist.broadcast, tensor), (dist.broadcast_object_list, [0])):
        with pytest.raises(ValueError, match="both"):
            fn(value, src=0, group_src=0)
        for kwargs in ({"src": -1}, {"src": 5}, {"group_src": 5}):
            with pytest.raises(RuntimeError, match="invalid root rank"):
                fn(value, **kwargs)
    with pytest.raises(ValueError, match="both"):
        dist.gather_object(1, dst=0, group_dst=0)
    for kwargs in ({"dst": 5}, {"group_dst": 5}):
        with pytest.raises(RuntimeError, match="invalid root rank"):
            dist.gather_object(1, **kwargs)
    with pytest.raises(ValueError, match="Invalid"):
        dist.P2POp("nope", tensor, 0)
    with pytest.raises(TypeError):
        dist.P2POp(dist.isend, [tensor], 0)
    with pytest.raises(ValueError, match="Must specify"):
        dist.P2POp(dist.irecv, tensor)
    with pytest.raises(ValueError, match="both"):
        dist.P2POp(dist.isend, tensor, 0, group_peer=0)
    with pytest.raises(IndexError):
        dist.batch_isend_irecv([])
    for invalid in ([dist.isend], (dist.P2POp(dist.isend, tensor, 0),)):
        with pytest.raises(ValueError, match="p2p_op_list"):
            dist.batch_isend_irecv(invalid)


def test_single_rank_work_and_validation(tmp_path):
    if dist.is_initialized():
        pytest.skip("requires an isolated default process group")
    dist.init_process_group("gloo", rank=0, world_size=1, timeout=_TIMEOUT,
                            init_method=(tmp_path / "single").as_uri())
    try:
        _check_errors()
        x = torch.ones(2)
        work = dist.all_reduce(x, async_op=True)
        assert isinstance(work, dist.Work)
        assert work.wait() is True and work.is_success()
        assert work.result()[0].tolist() == [1., 1.]
        assert work.get_future().wait()[0].tolist() == [1., 1.]
        assert work.synchronize() is None
        op = dist.P2POp(dist.irecv, x, group_peer=0)
        assert op.group is dist.group.WORLD and op.peer == op.group_peer == 0
    finally:
        dist.destroy_process_group()


def _check_work(rank, ready):
    x = torch.tensor([float(rank + 1)])
    if rank == 1:
        assert ready.wait(_TIMEOUT.total_seconds())
    work = dist.all_reduce(x, async_op=True)
    assert isinstance(work, dist.Work)
    future = work.get_future()
    if rank == 0:
        # Rank 1 hasn't entered the collective yet. No timing race.
        assert not work.is_completed() and not future.done()
        ready.set()
    assert work.wait(timeout=_TIMEOUT) is True
    assert work.is_completed() and work.is_success()
    assert work.wait() is True and work.synchronize() is None
    assert x.tolist() == work.result()[0].tolist() == future.wait()[0].tolist() == [3.]
    assert all(hasattr(work, name) for name in (
        "exception", "source_rank", "block_current_stream", "boxed", "unbox"))
    # Later synchronous work must not pass a queued collective on the wire.
    first = torch.tensor([float(rank + 1)])
    second = torch.tensor([float(rank + 4)])
    reduction = dist.all_reduce(first, async_op=True)
    broadcast = dist.broadcast(second, src=1, async_op=True)
    dist.barrier()
    assert broadcast.wait() and reduction.wait()
    assert first.tolist() == [3.] and second.tolist() == [5.]
    work = dist.barrier(async_op=True)
    assert work.wait() is True and work.result() == []


def _check_reductions(rank):
    op = dist.ReduceOp
    for reduction, expected in ((op.SUM, [3., 7.]), (op.AVG, [1.5, 3.5]),
                                (op.MIN, [1., 3.]), (op.MAX, [2., 4.]),
                                (op.PRODUCT, [2., 12.])):
        parts = [torch.full((2,), float(rank + offset)) for offset in (1, 3)]
        for fn, value in ((dist.reduce_scatter, parts),
                          (dist.reduce_scatter_tensor, torch.cat(parts))):
            out = torch.full((2,), -1.)
            assert fn(out, value, op=reduction) is None
            assert out.tolist() == [expected[rank]] * 2
    for reduction, ints, flags in ((op.BAND, [0, 2], [False, True]),
                                   (op.BOR, [3, 3], [True, True]),
                                   (op.BXOR, [3, 1], [True, False])):
        for tensor, expected in ((torch.tensor([rank + 1, rank + 2], dtype=torch.int32), ints),
                                 (torch.tensor([rank == 1, True]), flags)):
            assert dist.all_reduce(tensor, reduction) is None
            assert tensor.tolist() == expected
    parts = torch.tensor([rank + 1, rank + 2, rank + 3, rank + 4], dtype=torch.int32)
    output = torch.empty(2, dtype=torch.int32)
    work = dist.reduce_scatter_tensor(output, parts, op=op.BXOR, async_op=True)
    assert work.wait() is True
    assert output.tolist() == ([3, 1] if rank == 0 else [7, 1])
    for dtype in (torch.int32, torch.bool):
        with pytest.raises(RuntimeError, match="cast"):
            dist.reduce_scatter_tensor(torch.empty(2, dtype=dtype),
                                       torch.ones(4, dtype=dtype), op=op.AVG)


def _check_roots(rank):
    x = torch.tensor([float(rank + 1)])
    assert dist.broadcast(x, group_src=1, async_op=True).wait() is True
    assert x.tolist() == [2.]
    objs = [rank]
    assert dist.broadcast_object_list(objs, src=None) is None and objs == [0]
    gathered = [None, None] if rank == 0 else None
    assert dist.gather_object({"r": rank}, gathered, dst=None) is None
    if rank == 0:
        assert gathered == [{"r": 0}, {"r": 1}]
    group = dist.new_group([1], timeout=_TIMEOUT)
    if rank == 1:
        try:
            with pytest.raises(ValueError):
                dist.broadcast(x, group=group, src=0)
            with pytest.raises(RuntimeError, match="invalid root rank"):
                dist.broadcast(x, group=group, group_src=1)
            with pytest.raises(ValueError):
                dist.P2POp(dist.isend, x, group=group, group_peer=1)
            dist.broadcast(x, group=group, group_src=0)
            dist.broadcast_object_list(objs, group=group, group_src=0)
            out = [None]
            dist.gather_object(rank, out, group=group, group_dst=0)
            assert out == [1]
            op = dist.P2POp(dist.isend, x, group=group, group_peer=0)
            assert (op.peer, op.group_peer) == (1, 0)
            with pytest.raises(ValueError, match="same group"):
                dist.batch_isend_irecv([op, dist.P2POp(dist.irecv, x, 0)])
        finally:
            dist.destroy_process_group(group)
    else:
        assert dist.recv(x, group=group) == -1
        assert dist.irecv(x, group=group) is None


def _check_exchange(rank):
    peer = 1 - rank
    sent = torch.tensor([float(rank + 10), float(rank + 20)])
    buf = torch.empty_like(sent)
    for src in (0, None):
        if rank == 0:
            assert dist.send(sent, dst=1, tag=3) is None
        else:
            sender = dist.recv(buf, src=src, tag=3)
            assert type(sender) is int and sender == 0
            assert buf.tolist() == [10., 20.]
    for src in (peer, None):
        rx = dist.irecv(buf, src=src, tag=4)
        tx = dist.isend(sent, dst=peer, tag=4)
        assert isinstance(tx, dist.Work) and isinstance(rx, dist.Work)
        assert tx.wait() is True and rx.wait() is True
        assert rx.source_rank() == peer
        assert buf.tolist() == [peer + 10., peer + 20.]
    # Match by tag, including when an earlier frame needs to be buffered.
    other = torch.empty_like(buf)
    requests = [dist.irecv(buf, tag=7), dist.irecv(other, src=peer, tag=6),
                dist.isend(sent, peer, tag=6), dist.isend(sent + 1, peer, tag=7)]
    for work in requests:
        assert work.wait() is True
    assert buf.tolist() == [peer + 11., peer + 21.]
    assert other.tolist() == [peer + 10., peer + 20.]
    n = 4 * 1024 * 1024
    big = torch.full((n,), float(rank + 1))
    received = torch.empty_like(big)
    tx = dist.isend(big, dst=peer)
    rx = dist.irecv(received, src=peer)
    assert tx.wait() is True and rx.wait() is True
    assert received.sum().item() == n * (peer + 1)
    first = dist.P2POp(dist.isend, sent, peer, tag=5)
    second = dist.P2POp(dist.irecv, buf, group_peer=peer, tag=5)
    for op in (first, second):
        assert op.group is dist.group.WORLD and op.peer == op.group_peer == peer
    buf.zero_()
    for work in dist.batch_isend_irecv([first, second]):
        assert work.wait() is True
    assert buf.tolist() == [peer + 10., peer + 20.]


def _worker(rank, endpoint, ready):
    if isinstance(endpoint, int):
        store = dist.TCPStore("127.0.0.1", endpoint, 2, rank == 0, timeout=_TIMEOUT)
    else:
        store = dist.FileStore(endpoint, 2)
        store.set_timeout(_TIMEOUT)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=_TIMEOUT)
    try:
        _check_work(rank, ready)
        _check_reductions(rank)
        _check_roots(rank)
        _check_exchange(rank)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("transport", ["file", "tcp"])
def test_two_rank_gloo(transport, tmp_path):
    endpoint = str(tmp_path / "world")
    if transport == "tcp":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            endpoint = sock.getsockname()[1]
    ctx = multiprocessing.get_context("fork")
    ready = ctx.Event()
    workers = []
    try:
        for rank in range(2):
            child = ctx.Process(target=_worker, args=(rank, endpoint, ready))
            child.start()
            workers.append(child)
        for child in workers:
            child.join(timeout=90)
            assert child.exitcode == 0, f"Gloo worker {child.pid} exitcode={child.exitcode}"
    finally:
        for child in workers:
            if child.is_alive():
                child.kill()
            child.join(timeout=5)
