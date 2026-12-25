"""Checkpoint a nonzero ACL rank without staging through device zero."""
import io

import numpy as np
import pytest


@pytest.mark.npu
def test_npu_checkpoint_nonzero_rank():
    import torch

    if not hasattr(torch, "npu") or not torch.npu.is_available() or torch.npu.device_count() < 2:
        pytest.skip("requires two visible NPUs")
    previous = torch.npu.current_device()
    try:
        torch.npu.set_device(1)
        x = torch.arange(12, dtype=torch.float16, device="npu:1")
        y = torch.tensor([7.25, -1.5], dtype=torch.float32, device="npu:1")
        address = x.data_ptr()
        buf = io.BytesIO()
        torch.save({"x": x, "y": y, "view": x[2:6]}, buf)
        assert x.device.index == 1 and x.data_ptr() == address
        assert y.device.index == 1 and torch.npu.current_device() == 1
        buf.seek(0)
        values = torch.load(buf, map_location="cpu", weights_only=False)
        np.testing.assert_array_equal(values["x"].numpy(), np.arange(12, dtype=np.float16))
        np.testing.assert_array_equal(values["y"].numpy(), np.array([7.25, -1.5], dtype=np.float32))
        np.testing.assert_array_equal(values["view"].numpy(), np.arange(2, 6, dtype=np.float16))
    finally:
        torch.npu.set_device(previous)
