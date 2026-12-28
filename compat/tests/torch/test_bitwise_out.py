"""Public bitwise functions share TensorIterator-style output constraints."""
import os

import numpy as np
import pytest
import torch


@pytest.fixture
def device():
    return os.environ.get("JITTOR_TEST_DEVICES", "cpu").split(",")[0]


_BINARY = {
    "bitwise_and": np.bitwise_and,
    "bitwise_or": np.bitwise_or,
    "bitwise_xor": np.bitwise_xor,
    "bitwise_left_shift": np.left_shift,
    "bitwise_right_shift": np.right_shift,
}


@pytest.mark.parametrize("name", _BINARY)
def test_bitwise_keyword_broadcast_and_out(device, name):
    values = torch.tensor([1, 4], dtype=torch.int16, device=device)
    shifts = torch.tensor([[1], [2]], dtype=values.dtype, device=device)
    fn = getattr(torch, name)
    expected = _BINARY[name]([1, 4], [[1], [2]])
    for shape in ((2, 2), (0,)):
        out = torch.empty(shape, dtype=values.dtype, device=device)
        result = fn(input=values, other=shifts, out=out)
        assert result is out
        assert result.device == values.device
        assert result.dtype == values.dtype
        assert tuple(result.shape) == (2, 2)
        np.testing.assert_array_equal(result.cpu().numpy(), expected)
    with pytest.raises(TypeError):
        fn(values, shifts, out)
    with pytest.raises(TypeError):
        getattr(values, name)(shifts, out=out)
    with pytest.raises(TypeError):
        fn(values, shifts, input=values)
    bad = torch.empty(0, dtype=torch.bool, device=device)
    version = bad._version
    with pytest.raises(RuntimeError):
        fn(values, shifts, out=bad)
    assert bad._version == version and bad.numel() == 0
    np.testing.assert_array_equal(values.cpu().numpy(), [1, 4])


@pytest.mark.parametrize("name", _BINARY)
def test_bitwise_writes_strided_output_and_allows_exact_alias(device, name):
    fn = getattr(torch, name)
    x = torch.tensor([128, 2], dtype=torch.uint8, device=device)
    expected = _BINARY[name](np.array([128, 2], np.uint8), np.uint8(3))
    base = torch.zeros(4, dtype=torch.int16, device=device)
    out = base[::2]
    version = base._version
    assert fn(x, other=3, out=out) is out
    assert base._version == out._version == version + 1
    written = expected
    if name == "bitwise_left_shift" and x.device.type == "cuda":
        written = np.left_shift(np.array([128, 2], np.int16), np.int16(3))
    np.testing.assert_array_equal(base.cpu().numpy(), [written[0], 0, written[1], 0])
    by_method = getattr(x, name)(3)
    np.testing.assert_array_equal(by_method.cpu().numpy(), expected)
    version = x._version
    assert fn(input=x, other=3, out=x) is x
    assert x._version == version + 1
    np.testing.assert_array_equal(x.cpu().numpy(), expected)


@pytest.mark.parametrize("name", _BINARY)
@pytest.mark.parametrize("scalar_first", [False, True])
@pytest.mark.parametrize("shape", [(), (2,)])
def test_wrapped_integer_width(device, name, scalar_first, shape):
    tensor = torch.full(shape, 2, dtype=torch.uint8, device=device)
    args = (3, tensor) if scalar_first else (tensor, 3)
    fn = getattr(torch, name)
    result = fn(*args)
    assert result.device == tensor.device and result.dtype == torch.uint8
    values = np.full(shape, 2, dtype=np.uint8)
    ref = (np.uint8(3), values) if scalar_first else (values, np.uint8(3))
    np.testing.assert_array_equal(result.cpu().numpy(), _BINARY[name](*ref))


@pytest.mark.parametrize("name", _BINARY)
def test_zero_dimensional_tensor_is_weaker_than_a_vector(device, name):
    vector = torch.tensor([2, 7], device=device, dtype=torch.int16)
    count = torch.tensor(1, device=device, dtype=torch.int64)
    result = getattr(torch, name)(vector, count)
    assert result.dtype == torch.int16 and result.device == vector.device
    np.testing.assert_array_equal(result.cpu().numpy(), _BINARY[name]([2, 7], 1))


@pytest.mark.parametrize("source,target,value,wrapped", [
    (torch.uint8, torch.int16, 128, 0),
    (torch.int8, torch.int32, 100, 32),
    (torch.int16, torch.int64, -30000, 22144),
    (torch.int32, torch.int64, 1 << 30, 0),
])
def test_left_shift_wider_destination(device, source, target, value, wrapped):
    x = torch.tensor([value, 2], dtype=source, device=device)
    expected = value << 3 if x.device.type == "cuda" else wrapped
    for count in (3, torch.tensor(3, device=device, dtype=source), torch.full_like(x, 3)):
        base = torch.full((4,), -7, dtype=target, device=device)
        out = base[::2]
        version = base._version
        assert torch.bitwise_left_shift(x, count, out=out) is out
        assert base._version == version + 1
        assert base.tolist() == [expected, -7, 16, -7]
        assert torch.bitwise_left_shift(x, count).tolist() == [wrapped, 16]
    assert x.tolist() == [value, 2]


def test_bitwise_not_and_mixed_promotion(device):
    x = torch.tensor([128, 2], dtype=torch.uint8, device=device)
    y = torch.tensor([-1, 1], dtype=torch.int8, device=device)
    out = torch.empty(0, dtype=torch.int16, device=device)
    assert torch.bitwise_or(input=x, other=y, out=out) is out
    np.testing.assert_array_equal(out.cpu().numpy(), [-1, 3])
    assert torch.bitwise_not(input=out, out=out) is out
    np.testing.assert_array_equal(out.cpu().numpy(), [0, -4])
    assert torch.bitwise_xor(input=x, other=3).dtype == torch.uint8
    np.testing.assert_array_equal(torch.bitwise_xor(input=x, other=3).cpu().numpy(), [131, 1])
