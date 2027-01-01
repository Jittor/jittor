"""Explicit portable save protocols must reach both pickle writer paths."""
import io
import pickle
import zipfile

import pytest
import torch


@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
@pytest.mark.parametrize("as_file", [False, True])
def test_portable_explicit_protocol_roundtrip(tmp_path, protocol, as_file):
    dst = tmp_path / "actor.pt" if as_file else io.BytesIO()
    data = torch.tensor([1.5, -2., 0.25])
    torch.save({"param": data, "dt": torch.float64}, dst, pickle_protocol=protocol)
    if as_file:
        payload = dst.read_bytes()
    else:
        payload = dst.getvalue()
        dst.seek(0)
    assert payload[:4] == b"PK\x03\x04"
    archive = zipfile.ZipFile(io.BytesIO(payload))
    assert archive.read("archive/data.pkl")[:2] == bytes([0x80, protocol])
    restored = torch.load(dst, weights_only=True, map_location="cpu")
    assert restored["param"].tolist() == [1.5, -2., 0.25]
    assert restored["dt"] == torch.float64


@pytest.mark.parametrize("protocol", [2, 3, 4, 5])
def test_legacy_explicit_protocol_roundtrip(protocol):
    dst = io.BytesIO()
    data = torch.tensor([1.5, -2., 0.25])
    torch.save({"param": data, "dt": torch.float64}, dst,
               pickle_protocol=protocol, _use_new_zipfile_serialization=False)
    raw = dst.getvalue()
    assert raw[:2] == bytes([0x80, protocol])
    s = io.BytesIO(raw)
    pickle.load(s); pickle.load(s); pickle.load(s)
    assert raw[s.tell():s.tell() + 2] == bytes([0x80, protocol])
    dst.seek(0)
    restored = torch.load(dst, weights_only=True, map_location="cpu")
    assert restored["param"].tolist() == [1.5, -2., 0.25]
    assert restored["dt"] == torch.float64


def test_portable_positional_protocol_and_default():
    for args, expected in [((), 2), ((pickle, 5), 5)]:
        dst = io.BytesIO()
        torch.save({"step": 3}, dst, *args)
        payload = dst.getvalue()
        assert payload[:4] == b"PK\x03\x04"
        archive = zipfile.ZipFile(io.BytesIO(payload))
        assert archive.read("archive/data.pkl")[:2] == bytes([0x80, expected])
        dst.seek(0)
        assert torch.load(dst, weights_only=True) == {"step": 3}
