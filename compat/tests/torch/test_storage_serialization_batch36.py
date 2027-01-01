"""Focused regressions for storage and serialization contract batch 36."""
import io
import pickle
import os
import zipfile

import numpy as np
import pytest
import torch


def double_for_checkpoint(x):
    return x * 2


def test_storage_view_set_and_dtype_contract():
    base = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    view = base[2:4]
    target = torch.zeros(2)
    target.set_(view)
    assert target.tolist() == [3.0, 4.0]
    assert target.storage_offset() == view.storage_offset()
    assert target.data_ptr() == view.data_ptr()
    with pytest.raises(RuntimeError, match="Could not set tensor"):
        torch.zeros(2).set_(torch.tensor([1, 2], dtype=torch.int64))


def test_complex_and_storage_slice_contract():
    value = torch.tensor([1 + 2j, 3 - 4j])
    assert value.untyped_storage().tolist() == [
        0, 0, 128, 63, 0, 0, 0, 64,
        0, 0, 64, 64, 0, 0, 128, 192,
    ]
    data = torch.arange(8, dtype=torch.uint8)
    storage = data.untyped_storage()
    part = storage[2:5]
    part[0] = 200
    assert part.tolist() == [200, 3, 4]
    assert data.tolist() == [0, 1, 200, 3, 4, 5, 6, 7]
    assert part.data_ptr() == storage.data_ptr() + 2
    with pytest.raises(RuntimeError, match="slices are only supported"):
        _ = data.storage()[1:3]


def test_file_storage_mapping_and_validation(tmp_path):
    path = tmp_path / "values.bin"
    path.write_bytes(np.array([4.0, 5.0], dtype=np.float32).tobytes())
    mapped = torch.FloatStorage.from_file(str(path), shared=True, size=2)
    assert mapped.is_shared()
    assert mapped.filename == str(path)
    mapped[0] = 9.0
    assert np.fromfile(path, dtype=np.float32).tolist() == [9.0, 5.0]
    short = tmp_path / "short.bin"
    short.write_bytes(np.array([4.0], dtype=np.float32).tobytes())
    with pytest.raises(RuntimeError, match="smaller than the required mapping size"):
        torch.FloatStorage.from_file(str(short), shared=False, size=3)
    with pytest.raises(RuntimeError, match="No such file or directory"):
        torch.FloatStorage.from_file(str(tmp_path / "missing.bin"), shared=False, size=2)
    with pytest.raises(RuntimeError, match="dtype.*None"):
        torch.UntypedStorage.from_buffer(bytearray(8), "native")
    with pytest.raises(ValueError, match="invalid byte_order"):
        torch.FloatStorage.from_buffer(bytearray(8), "bogus")


def test_meta_storage_geometry_and_checkpoint_roundtrip():
    value = torch.empty(2, device="meta")
    assert value.untyped_storage().nbytes() == 8
    assert value.untyped_storage().data_ptr() == 0
    assert value.storage().size() == 2
    stream = io.BytesIO()
    torch.save({"value": value}, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)["value"]
    assert restored.is_meta and tuple(restored.shape) == (2,)


def test_zip_checkpoint_interoperability_shape_and_function():
    stream = io.BytesIO()
    torch.save({"tensor": torch.tensor([1.0, 2.0]), "f": double_for_checkpoint}, stream)
    payload = stream.getvalue()
    assert payload[:4] == b"PK\x03\x04"
    assert "archive/data.pkl" in zipfile.ZipFile(io.BytesIO(payload)).namelist()
    with pytest.raises(pickle.UnpicklingError):
        torch.load(io.BytesIO(payload))
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)
    assert restored["tensor"].tolist() == [1.0, 2.0]
    assert restored["f"](3) == 6


def test_legacy_checkpoint_roundtrip():
    stream = io.BytesIO()
    torch.save({"tensor": torch.tensor([1.0, 2.0])}, stream,
               _use_new_zipfile_serialization=False)
    assert stream.getvalue()[:4] == b"\x80\x02\x8a\x0a"
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)
    assert restored["tensor"].tolist() == [1.0, 2.0]


def test_weights_only_allowlist_matches_torch():
    cases = {
        "dtype": torch.float64,
        "complex": 1 + 2j,
        "set": {1, 2},
        "frozenset": frozenset({1, 2}),
    }
    for name, value in cases.items():
        stream = io.BytesIO()
        torch.save({"x": value}, stream)
        stream.seek(0)
        if name == "frozenset":
            with pytest.raises(pickle.UnpicklingError):
                torch.load(stream)
        else:
            assert type(torch.load(stream)["x"]).__name__ in {"dtype", name}


def test_from_file_shared_flag_reporting(tmp_path):
    path = tmp_path / "mapped.bin"
    path.write_bytes(np.zeros(2, dtype=np.float32).tobytes())
    private = torch.FloatStorage.from_file(str(path), shared=False, size=2)
    shared = torch.FloatStorage.from_file(str(path), shared=True, size=2)
    assert private.is_shared() is False
    assert shared.is_shared() is True


def test_legacy_weights_only_meta_and_sparse_all_inputs(tmp_path):
    values = {
        "meta": torch.empty((2, 3), device="meta"),
        "coo": torch.sparse_coo_tensor(
            torch.tensor([[0, 1], [1, 0]]), torch.tensor([1.5, 2.5]), (2, 2)
        ).coalesce(),
        "csr": torch.sparse_csr_tensor(
            torch.tensor([0, 1, 2]), torch.tensor([0, 1]),
            torch.tensor([1.5, 2.5]), size=(2, 2)
        ),
    }
    path = tmp_path / "legacy.pt"
    torch.save(values, path, _use_new_zipfile_serialization=False)
    for source in (path, open(path, "rb"), io.BytesIO(path.read_bytes())):
        loaded = torch.load(source, weights_only=True)
        assert loaded["meta"].is_meta
        assert loaded["coo"].is_sparse
        assert loaded["csr"].is_sparse_csr
        if hasattr(source, "close"):
            source.close()


def test_csr_zip_and_legacy_roundtrip():
    csr = torch.sparse_csr_tensor(
        torch.tensor([0, 1, 2]), torch.tensor([0, 1]),
        torch.tensor([1.5, 2.5]), size=(2, 2)
    )
    for legacy in (False, True):
        stream = io.BytesIO()
        torch.save({"x": csr}, stream, _use_new_zipfile_serialization=legacy)
        stream.seek(0)
        restored = torch.load(stream, weights_only=True)["x"]
        assert restored.is_sparse_csr
        assert restored.values().tolist() == [1.5, 2.5]
