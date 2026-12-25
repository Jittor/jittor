# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved. 
# Maintainers: 
#     Dun Liang <randonlang@gmail.com>. 
# 
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
import os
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


def test_ring_buffer_preserves_logical_order_for_strided_and_broadcast_vars():
    ring = jt.RingBuffer(1 << 16)
    base = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4)).sync()
    transposed = base.transpose(1, 0).sync()
    sliced = base[::2, 1::2].sync()
    row = jt.array(np.array([10.0, 20.0, 30.0], dtype=np.float32)).sync()
    broadcasted = row.broadcast((5, 3)).sync()
    scalar_bcast = jt.array(np.array([7.5], dtype=np.float32)).broadcast((4, 4)).sync()
    high_rank_t = jt.array(
        np.arange(24, dtype=np.float32).reshape((1,) * 9 + (3, 8))
    ).transpose(*range(9), 10, 9).sync()

    cases = [
        ("transposed", transposed, np.arange(12, dtype=np.float32).reshape(3, 4).T),
        ("sliced", sliced, np.arange(12, dtype=np.float32).reshape(3, 4)[::2, 1::2]),
        ("broadcasted", broadcasted, np.broadcast_to(np.array([10.0, 20.0, 30.0], dtype=np.float32), (5, 3))),
        ("scalar_bcast", scalar_bcast, np.full((4, 4), 7.5, dtype=np.float32)),
        ("high_rank_t", high_rank_t, np.arange(24, dtype=np.float32).reshape((1,) * 9 + (3, 8)).swapaxes(-1, -2)),
    ]
    for _name, var, expected in cases:
        ring.push(var)
        popped = ring.pop()
        assert tuple(popped.shape) == expected.shape
        np.testing.assert_array_equal(popped.numpy(), expected)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX multiprocess RingBuffer IPC test")
def test_ring_buffer_multiprocess_ipc_spilled_and_strided_vars():
    import subprocess
    import sys
    import textwrap

    # Run the fork-based multiprocess IPC test in a fresh CPU subprocess so
    # an already-initialized CUDA context in the parent pytest process is never
    # forked across os.fork().
    script = textwrap.dedent("""
        import multiprocessing as mp
        import numpy as np
        import jittor as jt

        ring = jt.RingBuffer(1 << 16)
        ctx = mp.get_context("fork")

        def _producer(rb):
            try:
                base = jt.array(np.arange(12, dtype=np.float32).reshape(3, 4)).sync()
                rb.push(base.transpose(1, 0).sync())
                rb.push(jt.array(np.array([1.0, 2.0, 3.0], dtype=np.float32)).broadcast((4, 3)).sync())
                spilled = np.arange(24, dtype=np.float32).reshape((1,) * 10 + (4, 6))
                rb.push(jt.array(spilled).transpose(*range(10), 11, 10).sync())
            except BaseException as exc:
                rb.push(("__error__", repr(exc)))

        proc = ctx.Process(target=_producer, args=(ring,))
        proc.start()
        items = []
        try:
            for _ in range(3):
                item = ring.pop()
                if isinstance(item, tuple) and len(item) == 2 and item[0] == "__error__":
                    raise AssertionError(f"producer child failed: {item[1]}")
                items.append(item)
        finally:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        assert proc.exitcode == 0, f"producer exited with {proc.exitcode}"
        got_t, got_b, got_s = items
        np.testing.assert_array_equal(got_t.numpy(), np.arange(12, dtype=np.float32).reshape(3, 4).T)
        np.testing.assert_array_equal(
            got_b.numpy(),
            np.broadcast_to(np.array([1.0, 2.0, 3.0], dtype=np.float32), (4, 3)),
        )
        np.testing.assert_array_equal(
            got_s.numpy(),
            np.arange(24, dtype=np.float32).reshape((1,) * 10 + (4, 6)).swapaxes(-1, -2),
        )
    """)
    env = dict(os.environ)
    env["JT_USE_CUDA"] = "0"
    env["use_cuda"] = "0"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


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
