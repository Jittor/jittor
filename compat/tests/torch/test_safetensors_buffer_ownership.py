"""A decoded tensor may retain only storage that belongs to that result."""

import gc

import numpy as np
import pytest
import torch

from jittor.compat.torch.serialization import safetensors as codec


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64", "int32", "int64", "uint8"])
def test_file_transfers_private_buffer_and_preserves_lifetime(tmp_path, monkeypatch, dtype):
    path = tmp_path / "private.safetensors"
    expected = np.arange(24, dtype=dtype).reshape(4, 6)
    codec._save_file({"x": torch.tensor(expected)}, path)
    observed = []
    original = torch.from_numpy

    def capture(array):
        observed.append(array.ctypes.data)
        return original(array)

    monkeypatch.setattr(torch, "from_numpy", capture)
    with codec._PySafeOpen(path) as reader:
        first = reader.get_tensor("x")
        assert observed == [first.data_ptr()]
        second = reader.get_tensor("x")
        assert first.data_ptr() != second.data_ptr()
    del reader
    gc.collect()
    np.testing.assert_array_equal(first.numpy(), expected)
    first.fill_(3)
    np.testing.assert_array_equal(second.numpy(), expected)


def test_caller_buffer_and_repeated_cached_selection_do_not_alias(tmp_path):
    expected = np.arange(12, dtype=np.float32).reshape(3, 4)
    raw = bytearray(expected.tobytes())
    value = codec._raw_to_tensor(raw, "F32", expected.shape, "cpu")
    value.fill_(7)
    assert raw == expected.tobytes()
    lazy = codec._PySafeSlice(raw, "F32", list(expected.shape))
    lazy[...].fill_(8)
    lazy[1:].fill_(9)
    np.testing.assert_array_equal(lazy[...].numpy(), expected)


def test_bfloat16_cached_slice_keeps_word_bits():
    bits = np.array([0x7FC1, 0x8000, 0x0001, 0xFF80], dtype=np.uint16)
    lazy = codec._PySafeSlice(bytearray(bits.tobytes()), "BF16", [2, 2])
    lazy[...].fill_(1)
    sliced = lazy[:, 0]
    result = sliced.view(torch.int16).numpy().astype(np.uint16)
    np.testing.assert_array_equal(result, bits[::2])


@pytest.mark.parametrize("idx", [3, (slice(None, None, 2), 4), (None, 0, -5),
                                 (0, 0, 0), (Ellipsis, Ellipsis), (0, slice(None, None, 0))])
def test_invalid_basic_index_does_not_read_payload(idx, monkeypatch):
    def unexpected(*args):
        pytest.fail("invalid basic index read the payload")

    monkeypatch.setattr(codec, "_read_range", unexpected)
    selection = codec._PySafeSlice(None, "F32", (3, 4), source=("x", None, 0, 48))
    with pytest.raises((IndexError, ValueError)):
        selection[idx]


def test_fresh_contiguous_selections_each_own_their_buffer(tmp_path, monkeypatch):
    path = tmp_path / "lazy.safetensors"
    expected = np.arange(12, dtype=np.float32).reshape(3, 4)
    codec._save_file({"x": torch.tensor(expected)}, path)
    observed = []
    original = torch.from_numpy

    def capture(array):
        observed.append(array.ctypes.data)
        return original(array)

    monkeypatch.setattr(torch, "from_numpy", capture)
    with codec._PySafeOpen(path) as reader:
        selection = reader.get_slice("x")
        first, second = selection[1:], selection[1:]
        assert observed == [first.data_ptr(), second.data_ptr()]
    first.fill_(7)
    np.testing.assert_array_equal(second.numpy(), expected[1:])
