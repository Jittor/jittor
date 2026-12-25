"""DLPack handoff of decoded video frames through the public Torch API."""
import gc
import weakref

import numpy as np
import pytest
import torch
from torch.utils.dlpack import from_dlpack, to_dlpack

from _device_assertions import require_residency


@pytest.mark.parametrize("capsule", [False, True])
def test_uint8_frame_outlives_producer(capsule):
    pixels = np.arange(24, dtype=np.uint8).reshape(2, 4, 3).copy()
    owner = weakref.ref(pixels)
    frame = from_dlpack(pixels.__dlpack__() if capsule else pixels)
    require_residency(frame, "cpu")
    assert frame.dtype == torch.uint8 and not frame.requires_grad
    pixels[0, 0, 0] = 42
    del pixels
    gc.collect()
    assert owner() is not None
    assert frame[0, 0, 0].item() == 42
    assert frame[1, 3, 2].item() == 23


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_capsule_alias_survives_source_release():
    frame = torch.arange(24, dtype=torch.float32, device="cuda").reshape(2, 4, 3)
    view = from_dlpack(to_dlpack(frame))
    assert view.data_ptr() == frame.data_ptr()
    del frame
    gc.collect()
    require_residency(view, "cuda")
    np.testing.assert_array_equal(view.cpu().numpy(), np.arange(24).reshape(2, 4, 3))
