"""CUDA RoI Align channel tiling, sampling and boundary contracts."""

import numpy as np
import pytest
import torch
from torchvision.ops import roi_align

import jittor as jt
from _helpers.capability import require_accelerator
from jittor.compat.torch import vision


pytestmark = pytest.mark.cuda


@pytest.fixture
def cuda_inference(monkeypatch):
    require_accelerator("cuda")

    def fail_composite(*args):
        pytest.fail("inference must use fused CUDA RoI Align")

    monkeypatch.setattr(vision, "_roi_align_composite", fail_composite)
    with torch.no_grad(), jt.flag_scope(backend_fallback="error"):
        yield


def _host(result):
    result.sync()
    assert result.location() == "device"
    return (result if result.dtype == torch.float64 else result.float()).cpu().numpy()


@pytest.mark.usefixtures("cuda_inference")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("ratio", [-1, 0, 1, 2, 3, 4])
def test_channel_tiles_match_scalar_channels(dtype, aligned, ratio):
    # Compare every channel with the odd-channel path, including the last
    # partial block. Transpose both inputs to exercise contiguous conversion.
    rng = np.random.default_rng(81)
    options = dict(dtype=getattr(torch, dtype), device="cuda")
    features = torch.tensor(rng.normal(size=(2, 320, 11, 9)), **options).transpose(2, 3)
    coords = [[0, -2, -1, 14, 13], [1, 0.125, 1.25, 10.5, 8.75],
              [1, 4, 5, 4, 5], [0, 7, 8, 2, 3], [0, 27, 29, 30, 32],
              [1, -8, -4, -6, -3], [0, 3, 1, 7, 6]]
    boxes = torch.tensor(np.array(coords).T.copy(), **options).transpose(0, 1)
    args = (boxes, (5, 7), 0.75, ratio, aligned)
    actual = _host(roi_align(features, *args))
    expected = np.concatenate([_host(roi_align(features[:, :159], *args)),
                               _host(roi_align(features[:, 159:], *args))], axis=1)
    np.testing.assert_array_equal(actual, expected)
    assert not actual[4:6].any()
    if aligned and ratio <= 0:
        assert not actual[2:4].any()


@pytest.mark.usefixtures("cuda_inference")
@pytest.mark.parametrize("ratio", [1, 2])
def test_boundary_nan_and_invalid_batch(ratio):
    features = torch.ones((1, 512, 3, 4), device="cuda")
    # A zero extent with aligned=True samples exactly (x-.5, y-.5).
    points = [(-1, -1), (4, 3), (-1.01, 2), (4.01, 2), (2, 3.01),
              (float("nan"), 0), (0, float("nan")), (float("nan"), 4),
              (-2, float("nan"))]
    boxes = [[0, x + 0.5, y + 0.5, x + 0.5, y + 0.5] for x, y in points]
    boxes.extend([[-1, 0, 0, 1, 1], [1, 0, 0, 1, 1]])
    output = _host(roi_align(features, torch.tensor(boxes, device="cuda"), 4,
                             sampling_ratio=ratio, aligned=True))
    expected = np.array([1, 1, 0, 0, 0, np.nan, np.nan, 0, 0, 0, 0])
    np.testing.assert_array_equal(output, np.broadcast_to(expected[:, None, None, None], output.shape))


@pytest.mark.usefixtures("cuda_inference")
@pytest.mark.parametrize("channels, count, pool", [(512, 100, 7), (256, 12, 14), (1, 65537, 1)])
def test_roi_and_channel_indexing(channels, count, pool):
    # Bilinear interpolation is exact on this affine map. Alternate images
    # across the grid.y limit to check the RoI stride independently of tiling.
    data = np.arange(2 * channels, dtype=np.float32).reshape(2, channels, 1, 1)
    data = data + np.arange(16, dtype=np.float32) + 2 * np.arange(16, dtype=np.float32)[:, None]
    features = torch.tensor(data, device="cuda")
    coords = np.tile(np.array([0, 0.5, 0.5, pool + 0.5, pool + 0.5], np.float32), (count, 1))
    coords[1::2, 0] = 1
    boxes = torch.tensor(coords, device="cuda")
    actual = _host(roi_align(features, boxes, pool, sampling_ratio=2, aligned=True))
    expected = data[coords[:, 0].astype(int), :, :pool, :pool] + 1.5
    np.testing.assert_array_equal(actual, expected)
    assert tuple(roi_align(features, boxes[:0], pool).shape) == (0, channels, pool, pool)
    assert tuple(roi_align(features, boxes, (0, pool)).shape) == (count, channels, 0, pool)
