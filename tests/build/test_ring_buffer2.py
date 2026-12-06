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


def test_shape_slot_poison_reuse():
    # Legal payload bytes become a bogus spilled NanoVector at the next wrap.
    buffer = jt.RingBuffer(2000)
    buffer.keep_numpy_array(True)
    poison = np.zeros(2000, dtype=np.uint8)
    poison[8] = 15
    buffer.push(poison)
    np.testing.assert_array_equal(buffer.pop(), poison)
    assert buffer.total_push() == buffer.total_pop() == 2021
    buffer.push("x" * 20)
    assert buffer.pop() == "x" * 20
    assert buffer.total_push() == buffer.total_pop() == 2068
    buffer.push(np.array([3], dtype=np.uint8))
    np.testing.assert_array_equal(buffer.pop(), [3])
    assert buffer.total_push() == buffer.total_pop() == 2090


@pytest.mark.parametrize("keep_numpy", [False, True])
@pytest.mark.parametrize("as_var", [False, True])
@pytest.mark.parametrize("rank", [2, 11, 32])
def test_shape_roundtrip(rank, as_var, keep_numpy):
    buffer = jt.RingBuffer(4096)
    buffer.keep_numpy_array(keep_numpy)
    # A reversed last axis exercises the strided copy path for NumPy inputs.
    expected = np.arange(6, dtype=np.float32).reshape((1,) * (rank-2) + (2, 3))
    expected = expected[..., ::-1]
    value = jt.array(expected) if as_var else expected
    buffer.push(value)
    result = buffer.pop()
    assert isinstance(result, np.ndarray if keep_numpy and not as_var else jt.Var)
    np.testing.assert_array_equal(result if isinstance(result, np.ndarray) else result.data, expected)
    shape_bytes = 16 if rank <= 10 else 8 * (rank+1)
    assert buffer.total_push() == buffer.total_pop() == 1 + shape_bytes + 4 + expected.nbytes


def test_packed_shape_wrap_and_scalar():
    buffer = jt.RingBuffer(2048)
    buffer.keep_numpy_array(True)
    buffer.push("x" * 2027)
    assert buffer.pop() == "x" * 2027
    assert buffer.total_pop() == 2036
    value = np.arange(6, dtype=np.uint8).reshape(2, 3)
    buffer.push(value)
    np.testing.assert_array_equal(buffer.pop(), value)
    # Protocol byte at 2036; the entire 16-byte shape moves to offset 2048.
    assert buffer.total_push() == buffer.total_pop() == 2074
    buffer.push(np.array(7, dtype=np.int32))
    result = buffer.pop()
    assert result.shape == (1,)
    np.testing.assert_array_equal(result, [7])


def test_empty_shape_and_oversize_error_frame():
    buffer = jt.RingBuffer(4096)
    buffer.keep_numpy_array(True)
    for shape in [(0, 3), (1,) * 10 + (0,), (1,) * 31 + (0,)]:
        value = np.empty(shape, dtype=np.float32)
        buffer.push(value)
        result = buffer.pop()
        assert result.shape == shape and result.size == 0
    before = buffer.total_push()
    buffer.push(np.zeros(10000, dtype=np.uint8))
    assert buffer.total_push() > before
    for _ in range(2):
        with pytest.raises(RuntimeError, match="WorkerError:.*Buffer size too small"):
            buffer.pop()
        assert buffer.total_pop() == before
    buffer.clear()
    buffer.push(np.array([9], dtype=np.int32))
    np.testing.assert_array_equal(buffer.pop(), [9])


@pytest.mark.parametrize("kind", ["numpy", "var", "spilled", "string"])
@pytest.mark.parametrize("wrapped_header", [False, True])
@pytest.mark.parametrize("cycle", [0, 1])
def test_empty_payload_boundary_keeps_offsets(kind, wrapped_header, cycle):
    buffer = jt.RingBuffer(2048)
    buffer.keep_numpy_array(True)
    for _ in range(cycle):
        buffer.push("x" * 2039)
        assert buffer.pop() == "x" * 2039
    if kind == "string":
        value, header_bytes, wrapped_end = "", 9, 2056
        start = 2044 if wrapped_header else 2048 - header_bytes
    else:
        shape = (1,) * 10 + (0,) if kind == "spilled" else (0,)
        value = np.empty(shape, dtype=np.uint8)
        if kind == "var":
            value = jt.array(value)
        header_bytes = 101 if kind == "spilled" else 21
        # Spilled rank fits before the wrap; eleven dimensions start at 2048.
        wrapped_end = 2140 if kind == "spilled" else 2068
        start = 2036 if wrapped_header else 2048 - header_bytes
    buffer.push("x" * (start - 9))
    assert buffer.pop() == "x" * (start - 9)
    assert buffer.total_push() == buffer.total_pop() == cycle * 2048 + start
    buffer.push(value)
    expected_end = cycle * 2048 + (wrapped_end if wrapped_header else 2048)
    # Check before pop: the regression rolls r behind l and would wait forever.
    assert buffer.total_push() == expected_end
    received = buffer.pop_for(100)
    if kind == "string":
        assert received == ""
    else:
        assert isinstance(received, jt.Var if kind == "var" else np.ndarray)
        assert tuple(received.shape) == shape
        assert (received.data if kind == "var" else received).size == 0
    assert buffer.total_pop() == expected_end
    buffer.push(17)
    assert buffer.pop_for(100) == 17
    assert buffer.total_push() == buffer.total_pop() == expected_end + 9


def test_spill_from_dimension_bits_with_low_rank():
    buffer = jt.RingBuffer(4096)
    buffer.keep_numpy_array(True)
    value = np.empty((1<<20, 1<<20, 1<<20, 0), dtype=np.uint8)
    buffer.push(value)
    result = buffer.pop()
    assert result.shape == value.shape and result.size == 0
    assert buffer.total_push() == buffer.total_pop() == 1 + 8 * 5 + 4


@pytest.mark.parametrize("as_var", [False, True])
def test_received_payload_survives_ring_reuse(as_var):
    buffer = jt.RingBuffer(2048)
    buffer.keep_numpy_array(True)
    original = np.arange(6, dtype=np.float32)
    value = jt.array(original) if as_var else original.copy()
    buffer.push(value)
    received = buffer.pop()
    buffer.clear()
    buffer.push(np.full(6, 99, dtype=np.float32))
    buffer.pop()
    np.testing.assert_array_equal(received.data if as_var else received, original)


def _send_shapes_after_fork(buffer):
    # Match Dataset workers: the child performs CPU IPC, even when its parent
    # already initialized CUDA. A fork does not provide a usable CUDA runtime.
    jt.jt_init_subprocess()
    # Reset device state first; this allocator-only scope never flushes an
    # inherited CUDA graph and restores the allocator policy on every exit.
    with jt.flag_scope(use_cuda_host_allocator=0):
        assert jt.flags.use_cuda == 0
        assert jt.flags.use_cuda_host_allocator == 0
        # Both the shape heap and payload are allocated after the fork.
        for rank in (11, 32):
            value = np.arange(6, dtype=np.float32).reshape((1,) * (rank-2) + (2, 3))
            buffer.push(value)
            buffer.push(jt.array(value))


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="requires fork shared mmap")
def test_spilled_shapes_across_processes():
    import multiprocessing
    buffer = jt.RingBuffer(4096)
    buffer.keep_numpy_array(True)
    process = multiprocessing.get_context("fork").Process(target=_send_shapes_after_fork, args=(buffer,))
    process.start()
    try:
        for rank in (11, 32):
            expected = np.arange(6, dtype=np.float32).reshape((1,) * (rank-2) + (2, 3))
            for cls in (np.ndarray, jt.Var):
                result = buffer.pop_for(10000)
                assert isinstance(result, cls)
                np.testing.assert_array_equal(result if cls is np.ndarray else result.data, expected)
        process.join(10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(10)


def test_shape_wire_validation():
    jt.tests.py_ring_buffer_shape_wire()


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
