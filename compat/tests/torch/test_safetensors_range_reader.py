"""Check exact disk access and ownership without requiring a large checkpoint."""

from concurrent.futures import ThreadPoolExecutor
import os
import threading

import numpy as np
import pytest

from jittor.compat.torch.serialization import _range_reader as ranges
from jittor.compat.torch.serialization import safetensors as codec


@pytest.mark.parametrize("method", ["preadv", "pread", "readinto"])
def test_nonzero_offset_short_reads_and_truncation(method, tmp_path, monkeypatch):
    path = tmp_path / "payload"
    data = bytes(range(97))
    path.write_bytes(data)
    source = ranges.RangeReader(path)
    if method != "preadv":
        monkeypatch.delattr(os, "preadv", raising=False)
    if method == "readinto":
        monkeypatch.delattr(os, "pread", raising=False)
    elif not hasattr(os, method):
        pytest.skip(f"{method} unavailable on this platform")
    elif method == "preadv":
        original = os.preadv
        monkeypatch.setattr(os, "preadv", lambda fd, v, pos: original(fd, [v[0][:3]], pos))
    else:
        original = os.pread
        monkeypatch.setattr(os, "pread", lambda fd, n, pos: original(fd, min(n, 3), pos))
    assert source.read(97, 0) == b""
    with source as file:
        with ThreadPoolExecutor(max_workers=3) as pool:
            parts = list(pool.map(lambda i: source.read(i, 29), range(20)))
        assert parts == [data[i:i+29] for i in range(20)]
        with pytest.raises(EOFError, match="97"):
            source.read(90, 8)
        assert not file.closed
    assert file.closed and source.file is None


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="positioned vector IO unavailable")
def test_parallel_read_covers_only_requested_bytes(tmp_path, monkeypatch):
    path = tmp_path / "storage"
    path.write_bytes(bytes(range(125)))
    monkeypatch.setattr(ranges, "_BLOCK", 12)
    spans = []
    original = os.preadv

    def observe(fd, vectors, pos):
        spans.append((pos, len(vectors[0])))
        return original(fd, vectors, pos)

    monkeypatch.setattr(os, "preadv", observe)
    source = ranges.RangeReader(path)
    assert source.read(7, 101) == bytes(range(7, 108))
    assert 2 <= len(spans) <= 8
    assert [i for pos, size in sorted(spans) for i in range(pos, pos + size)] == list(range(7, 108))
    assert source.file is None


@pytest.mark.skipif(not hasattr(os, "preadv"), reason="positioned vector IO unavailable")
def test_worker_failure_joins_siblings_before_close(tmp_path, monkeypatch):
    path = tmp_path / "storage"
    path.write_bytes(b"x" * 32)
    monkeypatch.setattr(ranges, "_BLOCK", 16)
    source = ranges.RangeReader(path)
    entered = threading.Barrier(2, timeout=10)
    release = threading.Event()
    finished = threading.Event()
    original = os.preadv

    def failing(fd, vectors, pos):
        if pos == 0:
            raise OSError("injected read error")
        entered.wait()
        assert release.wait(10)
        result = original(fd, vectors, pos)
        finished.set()
        return result

    monkeypatch.setattr(os, "preadv", failing)
    with ThreadPoolExecutor(max_workers=1) as caller:
        with source as file:
            future = caller.submit(source.read, 0, 32)
            entered.wait()
        try:
            assert not file.closed
        finally:
            release.set()
        with pytest.raises(OSError, match="injected read error"):
            future.result(timeout=10)
        assert finished.is_set() and file.closed
    monkeypatch.setattr(os, "preadv", original)
    assert source.read(0, 32) == b"x" * 32


def test_nested_reader_and_lazy_slice_after_exit(tmp_path, monkeypatch):
    path = tmp_path / "data.safetensors"
    import torch
    codec._save_file({"t": torch.arange(32, dtype=torch.int32)}, path)
    reader = codec._PySafeOpen(path)
    with reader:
        file = reader._owned_fh
        with reader:
            lazy = reader.get_slice("t")
            np.testing.assert_array_equal(lazy[2:4].numpy(), [2, 3])
        assert not file.closed
        assert reader._owned_fh is file
    assert file.closed
    np.testing.assert_array_equal(lazy[5:7].numpy(), [5, 6])
    assert reader._owned_fh is None


def test_short_payload_identifies_tensor_and_byte_in_full_and_lazy_reads(tmp_path):
    import torch

    path = tmp_path / "truncated.safetensors"
    codec._save_file({"a": torch.arange(3, dtype=torch.int32),
                      "b": torch.arange(8, dtype=torch.int32)}, path)
    with codec._PySafeOpen(path) as reader:
        lazy = reader.get_slice("b")
        boundary = path.stat().st_size - 2
        os.truncate(path, boundary)
        np.testing.assert_array_equal(reader.get_tensor("a").numpy(), np.arange(3))
        np.testing.assert_array_equal(lazy[:3].numpy(), np.arange(3))
        message = f"short safetensors payload at byte {boundary} for 'b'"
        with pytest.raises(EOFError, match=message):
            reader.get_tensor("b")
    for selection in (slice(-1, None), slice(None, None, 2)):
        with pytest.raises(EOFError, match=message):
            lazy[selection]
        assert reader._owned_fh is None
