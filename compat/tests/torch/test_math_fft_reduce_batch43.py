"""Regression coverage for Issue Batch 43 against PyTorch 2.11 contracts."""
import pytest
import torch


def test_pow_integer_contract_and_wraparound():
    for dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool):
        x = torch.tensor([2, 3], dtype=dtype)
        with pytest.raises(RuntimeError, match="Integers to negative integer powers"):
            torch.pow(x, -1)
        with pytest.raises(RuntimeError, match="Integers to negative integer powers"):
            x.pow(-1)
    got = torch.pow(torch.tensor([10, 2], dtype=torch.int32),
                    torch.tensor([10, 31], dtype=torch.int32))
    assert got.dtype is torch.int32
    assert got.tolist() == [1410065408, -2147483648]
    got64 = torch.pow(torch.tensor([2, 10], dtype=torch.int64),
                      torch.tensor([63, 20], dtype=torch.int64))
    assert got64.tolist() == [-9223372036854775808, 7766279631452241920]
    assert torch.pow(torch.tensor([3], dtype=torch.int32), 40).tolist() == [689956897]
    assert torch.pow(torch.tensor([2, 3], dtype=torch.int32), -1.0).dtype is torch.float32
    assert torch.pow(torch.tensor([2, 3], dtype=torch.int32), -1.0).tolist() == pytest.approx([0.5, 1 / 3])
    exp = torch.tensor([-1, -2], dtype=torch.int32)
    assert torch.pow(torch.tensor([2, 3], dtype=torch.int32), exp).tolist() == [0, 0]


def test_norm_complex_dtype_and_vector_norm_rejection():
    c64 = torch.tensor([1 + 1j, 2 - 1j, 3 + 0j, 4 + 2j], dtype=torch.complex64)
    c128 = c64.to(torch.complex128)
    assert torch.norm(c64).dtype is torch.float32
    assert torch.norm(c64).item() == pytest.approx(6.0)
    assert torch.norm(c128).dtype is torch.float64
    assert torch.norm(c128).item() == pytest.approx(6.0)
    x = torch.tensor([[1 + 2j, 3 - 1j], [2 + 0j, 4j]], dtype=torch.complex64)
    assert torch.norm(x, p=2, dim=0).tolist() == pytest.approx([3.0, 5.0990195274])
    assert torch.norm(x, p=2, dim=(0, 1)).item() == pytest.approx(5.916079998)
    assert torch.norm(torch.tensor([3., 4.], dtype=torch.float16)).dtype is torch.float16
    for value in (torch.tensor([3, 4], dtype=torch.int32), torch.tensor([True, False])):
        with pytest.raises(RuntimeError, match="Expected a floating point or complex"):
            torch.norm(value)
        with pytest.raises(RuntimeError, match="Expected a floating point or complex"):
            torch.linalg.vector_norm(value)


def test_reduction_bool_and_complex_errors():
    b = torch.tensor([True, False, True])
    assert torch.amin(b).dtype is torch.bool and torch.amin(b).item() is False
    assert torch.amax(b).dtype is torch.bool and torch.amax(b).item() is True
    lo, hi = torch.aminmax(b)
    assert lo.dtype is torch.bool and hi.dtype is torch.bool
    assert torch.min(b).dtype is torch.bool and torch.max(b).dtype is torch.bool
    with pytest.raises(RuntimeError, match="does not support bool"):
        torch.argmax(b)
    with pytest.raises(RuntimeError, match="does not support bool"):
        torch.argmin(b)
    c = torch.tensor([1 + 1j, 2 - 1j], dtype=torch.complex64)
    for fn in (lambda: torch.amin(c), lambda: torch.amax(c), lambda: torch.min(c),
               lambda: torch.max(c), lambda: torch.aminmax(c), lambda: torch.argmax(c),
               lambda: torch.argmin(c), lambda: torch.median(c)):
        with pytest.raises((RuntimeError, NotImplementedError)):
            fn()


def test_cumsum_cumprod_signature_and_bool_dtype():
    x = torch.tensor([1, 2], dtype=torch.int32)
    with pytest.raises(TypeError):
        torch.cumsum(x)
    with pytest.raises(TypeError):
        torch.cumprod(x)
    with pytest.raises(NotImplementedError):
        torch.cumsum(x, 0, dtype=torch.bool)
    with pytest.raises(NotImplementedError):
        torch.cumprod(torch.tensor([True, False]), 0, dtype=torch.bool)
    assert torch.cumsum(torch.tensor([100, 100], dtype=torch.int8), 0,
                        dtype=torch.int8).tolist() == [100, -56]
    assert torch.cumprod(torch.tensor([2, 3], dtype=torch.uint8), 0,
                         dtype=torch.uint8).tolist() == [2, 6]


def test_div_default_dtype_and_softmax_integer_rejection():
    old = torch.get_default_dtype()
    try:
        for default, expected in ((torch.float32, torch.float32), (torch.float64, torch.float64)):
            torch.set_default_dtype(default)
            a = torch.tensor([1, 1], dtype=torch.int64)
            assert torch.div(a, a).dtype is expected
            assert torch.true_divide(a, a).dtype is expected
            assert (a / a).dtype is expected
    finally:
        torch.set_default_dtype(old)
    i = torch.tensor([1, 2], dtype=torch.int32)
    b = torch.tensor([True, False])
    for fn in (lambda: torch.softmax(i, 0), lambda: torch.log_softmax(i, 0),
               lambda: torch.softmax(b, 0)):
        with pytest.raises(NotImplementedError):
            fn()
    for fn in (lambda: b // b, lambda: b % b, lambda: b ** b,
               lambda: torch.floor_divide(b, b), lambda: torch.remainder(b, b),
               lambda: torch.pow(b, b)):
        with pytest.raises(NotImplementedError):
            fn()
    with pytest.raises(RuntimeError, match="Negation"):
        _ = -b
    with pytest.raises(RuntimeError, match="Negation"):
        torch.neg(b)
    with pytest.raises(RuntimeError, match="Subtraction"):
        _ = b - b
    with pytest.raises(NotImplementedError):
        b.abs()


def test_fft_validation_contracts():
    x = torch.ones(4)
    for fn in (lambda: torch.fft.fft(x, norm="foo"),
               lambda: torch.fft.ifft(torch.ones(4, dtype=torch.complex64), norm="foo"),
               lambda: torch.fft.rfft(x, norm="foo"),
               lambda: torch.fft.fftn(x, norm="foo")):
        with pytest.raises(RuntimeError, match="Invalid normalization mode"):
            fn()
    for fn in (lambda: torch.fft.fft(torch.empty(0)),
               lambda: torch.fft.ifft(torch.empty(0, dtype=torch.complex64)),
               lambda: torch.fft.rfft(torch.empty(0))):
        with pytest.raises(RuntimeError, match="Invalid number of data points"):
            fn()
    with pytest.raises(RuntimeError, match="Unsupported dtype Half"):
        torch.fft.fft(torch.ones(4, dtype=torch.float16))
    with pytest.raises(RuntimeError, match="Unsupported dtype BFloat16"):
        torch.fft.fft(torch.ones(4, dtype=torch.bfloat16))
    with pytest.raises(TypeError):
        torch.fft.fft(x, n=2.5)
    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.fft.fft(torch.ones(2, 3), dim=2)


def test_segment_reduce_all_empty_returns_tensor():
    x = torch.tensor([1., 2., 3., 4.])
    lengths = torch.tensor([0, 0], dtype=torch.int64)
    for fn, expected in (
        (lambda: torch.segment_reduce(x, "prod", lengths=lengths, unsafe=True), [1., 1.]),
        (lambda: torch.segment_reduce(x, "sum", lengths=lengths, initial=5., unsafe=True), [5., 5.]),
        (lambda: torch.segment_reduce(x, "mean", lengths=lengths, initial=5., unsafe=True), [5., 5.]),
    ):
        out = fn()
        assert torch.is_tensor(out)
        assert isinstance(out, torch.Tensor)
        assert out.tolist() == expected
        assert torch.is_tensor(out + 1)
    x2 = torch.arange(8.).reshape(2, 4)
    l2 = torch.zeros((2, 2), dtype=torch.int64)
    out2 = torch.segment_reduce(x2, "prod", lengths=l2, axis=1, unsafe=True)
    assert torch.is_tensor(out2)
    assert out2.tolist() == [[1., 1.], [1., 1.]]
    with torch.no_grad():
        out3 = torch.segment_reduce(x.requires_grad_(), "prod", lengths=lengths, unsafe=True)
    assert torch.is_tensor(out3)


def test_r2_mixed_bool_subtraction_and_power_boundaries():
    b = torch.tensor([True, False])
    i = torch.tensor([1, 2], dtype=torch.int32)
    for fn in (lambda: b - i, lambda: i - b, lambda: b - 1, lambda: 1 - b,
               lambda: b.sub(i), lambda: torch.sub(input=b, other=i)):
        with pytest.raises(RuntimeError, match="bool tensor"):
            fn()
    assert (b ** True).dtype is torch.bool
    assert (b ** False).tolist() == [True, True]
    assert (b ** 2).dtype is torch.int64
    with pytest.raises(NotImplementedError):
        _ = b ** b


def test_r2_softmax_dtype_override_and_norm_dtype_category():
    i = torch.tensor([1, 2], dtype=torch.int32)
    for fn, dtype in ((torch.softmax, torch.float32), (torch.softmax, torch.float64),
                      (torch.log_softmax, torch.float32), (torch.log_softmax, torch.float64)):
        out = fn(i, 0, dtype=dtype)
        assert out.dtype is dtype
        assert torch.isfinite(out).all().item()
    c = torch.tensor([3 + 4j], dtype=torch.complex64)
    r = torch.tensor([3., 4.])
    with pytest.raises(RuntimeError, match="dtype should be complex"):
        torch.norm(c, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="dtype should be real"):
        torch.norm(r, dtype=torch.complex64)


def test_r2_fft_noop_complex_dtype_and_norm_message():
    for value, expected in ((torch.tensor(1.), torch.complex64),
                           (torch.tensor(1., dtype=torch.float64), torch.complex128)):
        for fn in (torch.fft.fftn, torch.fft.ifftn):
            assert fn(value).dtype is expected
            assert fn(value.reshape(1), dim=()).dtype is expected
    for fn in (torch.fft.fft, torch.fft.fftn):
        with pytest.raises(RuntimeError, match='Invalid normalization mode: "foo"'):
            fn(torch.ones(2), norm="foo")
    with pytest.raises(RuntimeError, match="Unsupported dtype Half"):
        torch.fft.fft(torch.ones(2, dtype=torch.float16))


def test_r2_reduction_out_dtype_and_duplicate_dims():
    b = torch.tensor([True, False])
    for fn in (torch.amin, torch.amax):
        with pytest.raises(RuntimeError, match="dtype"):
            fn(b, out=torch.empty((), dtype=torch.int32))
    out = torch.empty((), dtype=torch.int32)
    result = torch.min(b, out=out)
    assert result is out and result.dtype is torch.int32 and result.item() == 0
    out2 = torch.empty((), dtype=torch.int32)
    result2 = torch.max(b, out=out2)
    assert result2 is out2 and result2.item() == 1
    with pytest.raises(RuntimeError, match="multiple times"):
        torch.amin(torch.ones(2, 2), dim=(0, 0))


def test_r2_norm_dtype_narrowing_matches_torch():
    with pytest.raises(RuntimeError, match="narrowing"):
        torch.norm(torch.tensor([3., 4.], dtype=torch.float64), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="narrowing"):
        torch.norm(torch.tensor([3 + 4j], dtype=torch.complex128), dtype=torch.complex64)
    assert torch.norm(torch.tensor([3., 4.], dtype=torch.float32), dtype=torch.float64).dtype is torch.float64
    assert torch.norm(torch.tensor([3 + 4j], dtype=torch.complex64), dtype=torch.complex128).dtype is torch.float64


def test_r2_scalar_minmax_reject_integer_to_bool_out():
    x = torch.tensor([1, 2], dtype=torch.int32)
    for fn in (torch.min, torch.max):
        with pytest.raises(RuntimeError, match="canCast"):
            fn(x, out=torch.empty((), dtype=torch.bool))


def test_r2_log_softmax_error_names_operation():
    x = torch.tensor([1, 2], dtype=torch.int32)
    with pytest.raises(NotImplementedError, match="log_softmax"):
        torch.log_softmax(x, 0)
