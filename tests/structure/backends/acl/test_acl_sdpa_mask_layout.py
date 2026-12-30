"""Shape checks for the ACL SDPA route, independent of an Ascend device."""

import pytest

from _helpers.acl_recording_pipeline import build_pipeline


@pytest.mark.parametrize("shape,expected", [
    ((5, 7), (1, 1, 5, 7)),
    ((1, 5, 7), (1, 1, 5, 7)),
    ((4, 5, 7), (1, 4, 5, 7)),
    ((4, 1, 7), (1, 4, 1, 7)),
    ((2, 1, 5, 1), (2, 1, 5, 1)),
    ((2, 4, 5, 7), (2, 4, 5, 7)),
    ((2, 5, 7), None),  # A rank-three leading dimension denotes heads.
    ((4, 7, 5), None),
    ((7,), None),
    ((1, 1, 1, 5, 7), None),
])
def test_sdpa_mask_alignment(monkeypatch, shape, expected):
    load, _, _ = build_pipeline(monkeypatch)
    assert load("flashattention_op")._aligned_mask_shape(shape, (2, 4, 5, 7)) == expected
