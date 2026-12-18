"""SafeTensors complex64 (C64) and complex128 (C128) round-trip and slicing."""

import os
import tempfile

import numpy as np
import pytest
import torch


def test_safetensors_complex_roundtrip_and_slicing():
    from safetensors import safe_open
    from safetensors.torch import load, load_file, save, save_file

    c64 = torch.tensor([[1.0 + 2.0j, -3.5 + 0.25j], [0.0 - 4.0j, 2.5 + 1.5j]], dtype=torch.complex64)
    c128 = torch.tensor([1.25 - 2.75j, 4.0 + 0.0j, -0.5 + 3.125j], dtype=torch.complex128)

    raw = save({"c64": c64, "c128": c128})
    from_bytes = load(raw)
    assert from_bytes["c64"].dtype == torch.complex64
    assert from_bytes["c128"].dtype == torch.complex128
    np.testing.assert_allclose(from_bytes["c64"].numpy(), c64.numpy())
    np.testing.assert_allclose(from_bytes["c128"].numpy(), c128.numpy())

    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "complex.safetensors")
        save_file({"c64": c64, "c128": c128}, path)
        loaded = load_file(path)
        assert loaded["c64"].dtype == torch.complex64
        assert loaded["c128"].dtype == torch.complex128
        np.testing.assert_allclose(loaded["c64"].numpy(), c64.numpy())
        np.testing.assert_allclose(loaded["c128"].numpy(), c128.numpy())

        with safe_open(path, framework="pt", device="cpu") as fh:
            assert fh.get_dtype("c64") == "C64"
            assert fh.get_dtype("c128") == "C128"
            row1 = fh.get_slice("c64")[1]
            assert row1.dtype == torch.complex64
            np.testing.assert_allclose(row1.numpy(), c64[1].numpy())
