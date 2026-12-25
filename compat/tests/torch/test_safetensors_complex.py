"""Complex payload interoperability with the native SafeTensors reader."""

import json
import struct

import numpy as np
import pytest
import torch
import jittor as jt

from _helpers.capability import require_accelerator

safetensors = pytest.importorskip("safetensors")
from safetensors.torch import load, load_file, save, save_file


def test_c64_roundtrip_native_and_slices(tmp_path):
    array = np.array([[1+2j, -3.5+.25j], [-4j, 2.5+1.5j]], dtype="<c8")
    tensors = {"x": torch.tensor(array).transpose(0, 1), "empty": torch.empty(0, dtype=torch.complex64)}
    raw = save(tensors)
    native = dict(safetensors.deserialize(raw))
    assert native["x"]["dtype"] == "C64"
    assert native["x"]["data"] == array.T.tobytes()
    assert load(raw)["empty"].shape == (0,)
    path = str(tmp_path / "complex.safetensors")
    save_file(tensors, path)
    np.testing.assert_array_equal(load_file(path)["x"].numpy(), array.T)
    with safetensors.safe_open(path, framework="pt") as fh:
        assert fh.get_dtype("x") == "C64"
        np.testing.assert_array_equal(fh.get_slice("x")[1].numpy(), array.T[1])
        np.testing.assert_array_equal(fh.get_slice("x")[:, ::2].numpy(), array.T[:, ::2])


def test_complex_numpy_arrays_use_the_numpy_writer(tmp_path):
    from safetensors import numpy as sn

    array = np.array([1+2j, -3j], dtype=np.complex64)
    path = tmp_path / "existing.safetensors"
    sn.save_file({"x": array}, path)
    np.testing.assert_array_equal(sn.load_file(path)["x"], array)
    previous = path.read_bytes()

    # Validate the entire mapping before opening an existing destination.
    mixed = {"tensor": torch.tensor(array), "array": array}
    with pytest.raises(NotImplementedError, match="dtype"):
        save(mixed)
    with pytest.raises(NotImplementedError, match="dtype"):
        save_file(mixed, path)
    assert path.read_bytes() == previous


def test_c128_legacy_read_only(tmp_path):
    data = np.array([1.25-2.75j, 4+0j, -.5+3.125j], dtype="<c16")
    header = json.dumps({"x": {"dtype": "C128", "shape": [3], "data_offsets": [0, 48]}}).encode()
    header += b" " * (-len(header) % 8)
    legacy = load(struct.pack("<Q", len(header)) + header + data.tobytes())["x"]
    assert legacy.dtype == torch.complex128
    np.testing.assert_array_equal(legacy.numpy(), data)
    with pytest.raises(ValueError, match="C128"):
        save({"x": legacy})
    with pytest.raises(ValueError, match="C128"):
        save_file({"x": legacy}, str(tmp_path / "invalid.safetensors"))


def test_c64_cuda(tmp_path):
    require_accelerator("cuda")
    with jt.flag_scope(use_cuda=1, backend_fallback="error"):
        path = str(tmp_path / "cuda.safetensors")
        x = torch.tensor([1+2j, -3j], dtype=torch.complex64, device="cuda")
        save_file({"x": x}, path)
        loaded = load_file(path, device="cuda")["x"]
        assert loaded.device.type == "cuda"
        np.testing.assert_array_equal(loaded.cpu().numpy(), [1+2j, -3j])
