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


@pytest.mark.parametrize("name,expected", [
    ("add", [4, 6, 8]), ("sub", [0, 2, 4]),
    ("bitwise_and", [0, 0, 0]), ("bitwise_or", [3, 5, 7]),
    ("bitwise_xor", [3, 5, 7]), ("bitwise_not", [-3, -5, -7]),
    ("bitwise_left_shift", [4, 8, 12]), ("bitwise_right_shift", [1, 2, 3]),
])
def test_elementwise_out_checks_original_views(name, expected):
    device = os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]
    base = torch.tensor([2, 3, 4, 5, 6, 7], dtype=torch.int32, device=device)
    rhs = torch.ones(3, dtype=base.dtype, device=device)
    fn = getattr(torch, name)
    kwargs = {"alpha": 2} if name in ("add", "sub") else {}
    args = (base[:3],) if name == "bitwise_not" else (base[:3], rhs)
    version = base._version
    # Scaling an overlapping RHS must not hide its original storage.
    for operands in (args, args[::-1]) if len(args) == 2 else (args,):
        with pytest.raises(RuntimeError, match="single memory location"):
            fn(*operands, out=base[1:4], **kwargs)
        assert base.tolist() == [2, 3, 4, 5, 6, 7] and base._version == version

    repeated = torch.tensor([17], dtype=base.dtype, device=device).expand(3)
    with pytest.raises(RuntimeError, match="single memory location"):
        fn(*args, out=repeated, **kwargs)
    assert repeated.tolist() == [17, 17, 17]

    # Interleaved, disjoint views and an exact alias are both writable.
    src = base[::2]
    for dst in (base[1::2], src):
        version = base._version
        assert fn(src, *args[1:], out=dst, **kwargs) is dst
        assert dst.tolist() == expected and base._version == version + 1
