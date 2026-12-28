"""The compatibility runtime does not implement packed quantized engines."""
import importlib

import pytest
import torch


def test_quantized_backend_capability_and_identity():
    q = importlib.import_module("torch.backends.quantized")
    assert q is torch.backends.quantized
    assert q.engine == "none" and q.supported_engines == []
    engines = q.supported_engines
    engines.append("x86")
    assert q.supported_engines == []
    with pytest.raises(RuntimeError):
        q.supported_engines = ["fbgemm"]
    for requested in ("qnnpack", "x86", "fbgemm", "onednn", "invalid-test-engine"):
        with pytest.raises(RuntimeError):
            q.engine = requested
        assert q.engine == "none" and q.supported_engines == []
