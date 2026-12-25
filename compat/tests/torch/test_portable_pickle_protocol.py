"""Explicit portable save protocols must reach both pickle writer paths."""
import io
import pickle

import pytest
import torch


@pytest.mark.parametrize("protocol", [4, 5])
@pytest.mark.parametrize("as_file", [False, True])
def test_portable_explicit_protocol_roundtrip(tmp_path, protocol, as_file):
    dst = tmp_path / "actor.pt" if as_file else io.BytesIO()
    data = torch.tensor([1.5, -2., 0.25])
    torch.save({"param": data}, dst, pickle_protocol=protocol)
    if as_file:
        header = dst.read_bytes()[:2]
    else:
        header = dst.getvalue()[:2]
        dst.seek(0)
    assert header == bytes([0x80, protocol])
    restored = torch.load(dst, weights_only=True, map_location="cpu")
    assert restored["param"].tolist() == [1.5, -2., 0.25]


def test_portable_positional_protocol_and_default():
    for args, expected in [((), pickle.DEFAULT_PROTOCOL), ((pickle, 5), 5)]:
        dst = io.BytesIO()
        torch.save({"step": 3}, dst, *args)
        assert dst.getvalue()[:2] == bytes([0x80, expected])
        dst.seek(0)
        assert torch.load(dst, weights_only=True) == {"step": 3}
