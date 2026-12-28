"""Operand spelling and duplicate detection on native-backed public APIs."""
import os

import pytest
import torch


@pytest.mark.parametrize("name", (
    "atan2", "arctan2", "hypot", "mul", "multiply", "maximum", "minimum", "bmm",
))
def test_binary_keyword_out_and_duplicate(name):
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    left = torch.tensor([[[1.0, 2.0], [-3.0, 4.0]]], device=device)
    right = torch.tensor([[[2.0, 3.0], [0.0, 1.0]]], device=device)
    fn = getattr(torch, name)
    key = "mat2" if name == "bmm" else "other"
    expected = fn(left, right)
    for args, named in (((), {"input": left}), ((left,), {})):
        out = torch.zeros_like(expected)
        result = fn(*args, **named, **{key: right}, out=out)
        assert result is out
        assert torch.equal(result, expected)
    with pytest.raises(TypeError):
        fn(left, right, **{key: right})
    with pytest.raises(TypeError):
        fn(left, input=left, **{key: right})
