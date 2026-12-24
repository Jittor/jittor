"""CUDA NMS mask boundaries, including adjacent classes with different layouts."""

import numpy as np
import pytest
import torch
from torchvision.ops import batched_nms, nms

from _helpers.capability import require_accelerator
from jittor._runtime import forbid_backend_fallbacks


def test_packed_row_intervals_tile_class_slice():
    for length in range(2049, 4033):
        words = (length + 31) // 32
        rows = np.arange(length, dtype=np.int64)
        block = rows >> 5
        starts = (32 * block * words - 16 * block * (block - 1)
                  + (rows & 31) * (words - block))
        # word - block sweeps every index in [0, words - block).
        # Checking both endpoints and adjacency covers every (row, word).
        ends = starts + (words - block)
        assert starts[0] == 0 and np.all(starts < ends)
        assert np.array_equal(ends[:-1], starts[1:])
        assert ends[-1] == length + 16 * words * (words - 1) <= length * 64


def _inputs(lengths, pattern, dtype, id_dtype):
    rows = np.concatenate([np.arange(length) for length in lengths])
    ids = [-7, 2**50, 2**50 + 1] if id_dtype == np.int64 else [-7, 0, 1]
    classes = np.repeat(np.array(ids[:len(lengths)], dtype=id_dtype), lengths)
    # A small integer grid keeps even the half inputs exact. Repeated
    # locations test ties, including across 32-bit word boundaries.
    cells = rows.copy()
    if pattern == "mixed":
        cells = (rows * 97) % 997
    elif pattern == "identical":
        cells.fill(0)
    elif pattern == "dense":
        cells %= 4
    xy = np.column_stack((cells % 128, cells // 128))
    width = 8 if pattern == "dense" else 2
    xy *= 1 if pattern == "dense" else 3
    boxes = np.column_stack((xy, xy + width)).astype(dtype)
    scores = ((rows * 13) % 29).astype(dtype)
    order = np.random.default_rng(17).permutation(len(rows))
    return boxes[order], scores[order], classes[order]


def _check(inputs, threshold, *, single=False):
    def run(device):
        # CPU candidate cannot compile half max(half, float). Promote only
        # the reference. All coordinates and score ties are exactly representable.
        boxes, scores, classes = (
            torch.tensor(x.astype(np.float32) if device == "cpu" and x.dtype == np.float16
                         else x, device=device) for x in inputs
        )
        if device == "cuda":
            assert boxes.dtype == scores.dtype == getattr(torch, inputs[0].dtype.name)
            assert classes.dtype == getattr(torch, inputs[2].dtype.name)
        result = (nms(boxes, scores, threshold) if single else
                  batched_nms(boxes, scores, classes, threshold))
        assert result.device.type == device and result.dtype == torch.int64
        result.sync()
        if device == "cuda" and result.numel():
            assert result.location() == "device"
        return result.cpu().numpy()

    with forbid_backend_fallbacks():
        expected = run("cpu")
        actual = run("cuda")
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("length,pattern,threshold", [
    (0, "sparse", 0.5),
    (2047, "mixed", 0.3),
    (2048, "sparse", 0.0),
    (2049, "sparse", 0.5),
    (2049, "identical", 0.5),
    (2061, "dense", 0.9),
    (2080, "identical", 1.0),
    (3000, "mixed", 0.0),
    (3072, "mixed", 0.3),
    (4001, "sparse", 0.5),
    (4031, "dense", 0.9),
    (4032, "mixed", 0.5),
    (4032, "dense", 0.5),
    (4033, "identical", 0.3),
    (4064, "mixed", 0.5),
    (4096, "sparse", 0.0),
    (4098, "mixed", 0.5),
])
def test_nms_mask_boundaries(length, pattern, threshold, dtype):
    require_accelerator("cuda")
    inputs = _inputs([length], pattern, dtype, np.int64)
    _check(inputs, threshold)
    _check(inputs, threshold, single=True)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("id_dtype", [np.int32, np.int64])
@pytest.mark.parametrize("lengths", [(37, 4001, 4098), (2049, 2049)])
def test_batched_nms_adjacent_classes(lengths, dtype, id_dtype):
    require_accelerator("cuda")
    _check(_inputs(lengths, "mixed", dtype, id_dtype), 0.5)
