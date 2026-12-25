# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import jittor as jt
import unittest
import numpy as np
import random
from _helpers.assertions import expect_error
from jittor.dataset.mnist import MNIST
import jittor.transform as trans
from tqdm import tqdm
import pytest

class BBox:
    def __init__(self, x):
        self.x = x

    def __eq__(self, other):
        return bool((self.x == other.x).all())

def test_ring_buffer():
    buffer = jt.RingBuffer(2000)
    def test_send_recv(data):
        print("test send recv", type(data))
        buffer.push(data)
        recv = buffer.pop()
        if isinstance(data, (np.ndarray, jt.Var)):
            actual = recv.data if isinstance(recv, jt.Var) else recv
            expected = data.data if isinstance(data, jt.Var) else data
            np.testing.assert_array_equal(actual, expected)
        else:
            assert data == recv

    n_byte = 0
    test_send_recv(1)
    n_byte += 1 + 8
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()
    test_send_recv(100000000000)
    n_byte += 1 + 8
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()

    test_send_recv(1e-5)
    n_byte += 1 + 8
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()
    test_send_recv(100000000000.0)
    n_byte += 1 + 8
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()

    test_send_recv("float32")
    n_byte += 1 + 8 + 7
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()
    test_send_recv("")
    n_byte += 1 + 8 + 0
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()
    test_send_recv("xxxxxxxxxx")
    n_byte += 1 + 8 + 10
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()

    test_send_recv([1,0.2])
    n_byte += 1 + 8 + 1 + 8 + 1 + 8
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()
    test_send_recv({'asd':1})
    n_byte += 1 + 8 + 1 + 8 + 3 + 1 + 8
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push()

    test_send_recv(np.random.rand(10,10))
    n_byte += 1 + 16 + 4 + 10*10*8
    assert n_byte == buffer.total_pop() and n_byte == buffer.total_push(), \
        (n_byte, buffer.total_pop(), n_byte, buffer.total_push())
    view = np.arange(100, dtype=np.float64).reshape(10, 10)[:, ::2]
    view_buffer = jt.RingBuffer(2000)
    view_buffer.push(view)
    np.testing.assert_array_equal(view_buffer.pop().data, view)
    test_send_recv(test_ring_buffer)

    test_send_recv(jt.array(np.random.rand(10,10)))

    bbox = BBox(jt.array(np.random.rand(10,10)))
    test_send_recv(bbox)

    expect_error(
        lambda: test_send_recv(np.random.rand(10,1000)),
        exc_type=RuntimeError,
        match="Buffer size too small",
    )


@pytest.mark.parametrize("keep_numpy", [False, True])
def test_ring_buffer_reuses_unaligned_slots_for_packed_and_spilled_shapes(keep_numpy):
    ring = jt.RingBuffer(1024)
    ring.keep_numpy_array(keep_numpy)
    values = np.arange(24, dtype=np.float32).reshape(4, 6)
    high_rank = values.reshape((1,) * 10 + values.shape)
    for step in range(16):
        for item in (values, high_rank, high_rank[..., ::2], jt.array(high_rank)):
            ring.push(item)
            received = ring.pop()
            assert isinstance(received, np.ndarray) == (keep_numpy and isinstance(item, np.ndarray))
            actual = received if isinstance(received, np.ndarray) else received.numpy()
            expected = item if isinstance(item, np.ndarray) else item.numpy()
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
        ring.push(("cycle" * step, step))
        assert tuple(ring.pop()) == ("cycle" * step, step)
    assert ring.total_pop() == ring.total_push() > 1024 * 4


@pytest.mark.parametrize("keep_numpy", [False, True])
@pytest.mark.parametrize("eager_views", [0, 1])
def test_ring_buffer_packs_noncontiguous_and_broadcast_native_vars(keep_numpy, eager_views):
    ring = jt.RingBuffer(4096)
    ring.keep_numpy_array(keep_numpy)
    base_np = np.arange(24, dtype=np.float32).reshape(4, 6)
    row_np = np.arange(6, dtype=np.float32).reshape(1, 6)
    hi_np = np.arange(24, dtype=np.float32).reshape((1,) * 9 + (4, 6))
    with jt.flag_scope(eager_storage_views=eager_views, transpose_storage_view=1):
        base = jt.array(base_np).sync()
        row = jt.array(row_np).sync()
        hi = jt.array(hi_np).sync()

        transposed = base.transpose(1, 0)
        permuted = base._storage_permute((1, 0))
        strided = base[:, ::2]
        strided_hi = hi[..., ::2]
        transposed_hi = hi._storage_permute(tuple(range(9)) + (10, 9))
        broadcasted = row.expand(4, 6)
        broadcasted_hi = jt.array(np.arange(6, dtype=np.float32).reshape((1,) * 10 + (6,))).sync().expand((1,) * 9 + (4, 6))
        empty = jt.zeros((0, 6), dtype="float32")
        bf16_strided = jt.array(base_np).bfloat16().sync()._storage_permute((1, 0))

        # Confirm the views are genuinely strided / zero-stride storage views.
        assert not transposed._storage_is_contiguous()
        assert not permuted._storage_is_contiguous()
        assert not strided._storage_is_contiguous()
        assert 0 in tuple(broadcasted._storage_strides())

        cases = [
            (transposed, base_np.T),
            (permuted, base_np.T),
            (strided, base_np[:, ::2]),
            (strided_hi, hi_np[..., ::2]),
            (transposed_hi, np.swapaxes(hi_np, -1, -2)),
            (broadcasted, np.broadcast_to(row_np, (4, 6))),
            (broadcasted_hi, np.broadcast_to(row_np.reshape((1,) * 10 + (6,)), (1,) * 9 + (4, 6))),
            (empty, np.zeros((0, 6), dtype=np.float32)),
            (bf16_strided, bf16_strided.numpy()),
        ]
        for var, expected in cases:
            ring.push(var)
            received = ring.pop()
            assert isinstance(received, jt.Var)
            assert tuple(received.shape) == expected.shape
            assert received.dtype == var.dtype
            np.testing.assert_array_equal(received.numpy(), expected)
    assert ring.total_pop() == ring.total_push()


@pytest.mark.parametrize("use_numpy", [False, True])
def test_ring_buffer_empty_payload_at_exact_ring_boundary(use_numpy):
    # A 1024-byte ring wraps at offset 1024. Pushing "X" * 994 writes 1 + 8 + 994 = 1003
    # bytes; the 21-byte array header (1 tag + 16 RingShape + 4 dtype) lands the
    # zero-byte payload cursor on exact boundary 1024, which previously rewound offset to 0.
    ring = jt.RingBuffer(1024)
    ring.keep_numpy_array(use_numpy)
    ring.push("X" * 994)
    assert ring.pop() == "X" * 994
    assert ring.total_push() == 1003 and ring.total_pop() == 1003

    empty_np = np.zeros((0, 6), dtype=np.float32)
    payload = empty_np if use_numpy else jt.array(empty_np)
    ring.push(payload)
    assert ring.total_push() == 1024
    received = ring.pop()
    assert ring.total_pop() == 1024
    actual = received if isinstance(received, np.ndarray) else received.numpy()
    assert actual.shape == (0, 6) and actual.dtype == np.float32

    # Subsequent nonempty round trip must advance cleanly without cursor corruption.
    followup = np.arange(12, dtype=np.float32).reshape(3, 4)
    ring.push(followup if use_numpy else jt.array(followup))
    got = ring.pop()
    got_np = got if isinstance(got, np.ndarray) else got.numpy()
    np.testing.assert_array_equal(got_np, followup)
    assert ring.total_push() == ring.total_pop() > 1024


def _ring_buffer_ipc_producer(ring, done_event):
    arr = np.arange(24, dtype=np.float32).reshape((1,) * 10 + (4, 6))
    row = np.arange(6, dtype=np.float32).reshape((1,) * 10 + (1, 6))
    with jt.flag_scope(eager_storage_views=1, transpose_storage_view=1):
        v = jt.array(arr).sync()
        b = jt.array(row).sync().broadcast((1,) * 10 + (4, 6))
        ring.push(arr[..., ::2])
        ring.push(v._storage_permute(tuple(range(10)) + (11, 10)))
        ring.push(b)
        ring.push(jt.array(np.zeros((0, 6), dtype=np.float32)))
    # Keep the inherited RingBuffer wrapper alive until the parent finishes
    # popping so the child's ~RingBuffer() does not set shared `is_stop` early.
    done_event.wait(timeout=30)


def _run_posix_fork_ring_buffer_ipc():
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    ring = jt.RingBuffer(65536)
    done_event = ctx.Event()
    hi_np = np.arange(24, dtype=np.float32).reshape((1,) * 10 + (4, 6))
    expected_strided = hi_np[..., ::2]
    expected_transposed = np.swapaxes(hi_np, -1, -2)
    expected_broadcast = np.broadcast_to(
        np.arange(6, dtype=np.float32).reshape((1,) * 10 + (1, 6)),
        (1,) * 10 + (4, 6),
    )

    proc = ctx.Process(target=_ring_buffer_ipc_producer, args=(ring, done_event))
    proc.start()
    try:
        got_strided = ring.pop_for(30000)
        got_transposed = ring.pop_for(30000)
        got_broadcast = ring.pop_for(30000)
        got_empty = ring.pop_for(30000)
        assert ring.total_pop() == ring.total_push()
    finally:
        done_event.set()
        proc.join(timeout=30)
        if proc.is_alive():
            ring.stop()
            proc.terminate()
            proc.join(timeout=5)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=5)
    assert proc.exitcode == 0, f"producer exited with {proc.exitcode}"
    np.testing.assert_array_equal(got_strided.numpy(), expected_strided)
    np.testing.assert_array_equal(got_transposed.numpy(), expected_transposed)
    np.testing.assert_array_equal(got_broadcast.numpy(), expected_broadcast)
    assert tuple(got_empty.shape) == (0, 6) and got_empty.dtype == jt.float32
    del ring


def test_ring_buffer_cross_process_spilled_shape_and_strided_var():
    import multiprocessing as mp
    from _helpers.child_process import run_python_child

    if "fork" not in mp.get_all_start_methods():
        pytest.skip("POSIX shared-mmap RingBuffer IPC test requires fork")

    # Run the fork-based POSIX MAP_SHARED RingBuffer IPC test in a fresh
    # single-threaded CPU subprocess (via _helpers.child_process so PYTHONPATH
    # stays pinned to this checkout) so prior CUDA/worker threads in the pytest
    # parent cannot interfere with fork().
    script = (
        "import importlib.util; "
        f"spec = importlib.util.spec_from_file_location('_rb_ipc', {__file__!r}); "
        "mod = importlib.util.module_from_spec(spec); "
        "spec.loader.exec_module(mod); "
        "mod._run_posix_fork_ring_buffer_ipc()"
    )
    proc = run_python_child(
        ["-c", script],
        env={"JT_USE_CUDA": "0", "use_cuda": "0"},
        timeout=180,
        text=True,
        without_torch_mode=True,
    )
    assert proc.returncode == 0, (
        f"cross-process RingBuffer IPC failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


class TestRingBuffer(unittest.TestCase):

    def test_ring_buffer(self):
        test_ring_buffer()

    # Downloads an external dataset archive; see the note in
    # tests/models/test_resnet.py.
    @pytest.mark.network
    @unittest.expectedFailure
    def test_dataset(self):
        # KI-TEST-001: the repeated dataset/RingBuffer path remains unstable.
        self.train_loader = MNIST(train=True, transform=trans.Resize(224)) \
            .set_attrs(batch_size=300, shuffle=True)
        self.train_loader.num_workers = 1
        import time
        for batch_idx, (data, target) in tqdm(enumerate(self.train_loader)):
            # time.sleep(5)
            # print("break")
            # break
            # self.train_loader.display_worker_status()
            if batch_idx > 30:
                break
            pass
        for batch_idx, (data, target) in tqdm(enumerate(self.train_loader)):
            # time.sleep(5)
            # print("break")
            # break
            # self.train_loader.display_worker_status()
            if batch_idx > 300:
                break
            pass
        

if __name__ == "__main__":
    unittest.main()
