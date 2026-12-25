"""torch.testing.assert_close formats custom messages only for mismatches."""
import pytest
import torch


def test_matching_values_and_invalid_tolerances_do_not_format_messages():
    def unexpected(message):
        pytest.fail(f"unexpected callback: {message}")

    actual = torch.tensor([1.0, 2.0])
    torch.testing.assert_close(actual, actual.clone(), msg=unexpected)
    torch.testing.assert_close(actual, actual.to(torch.float64), check_dtype=False, msg=unexpected)
    with pytest.raises(ValueError):
        torch.testing.assert_close(actual, actual, rtol=0.0, msg=unexpected)


@pytest.mark.parametrize("mismatch", ["values", "shape", "dtype"])
def test_assert_close_callback_receives_original_failure_once(mismatch):
    actual = torch.tensor([1.0, 2.0])
    if mismatch == "values":
        expected = torch.tensor([1.0, 4.0])
    elif mismatch == "shape":
        expected = torch.tensor([1.0, 2.0, 3.0])
    else:
        expected = actual.to(torch.float64)

    with pytest.raises(AssertionError) as original:
        torch.testing.assert_close(actual, expected)
    default = str(original.value)
    assert default
    messages = []

    def format_error(message):
        messages.append(message)
        return "values: " + message

    with pytest.raises(AssertionError) as formatted:
        torch.testing.assert_close(actual, expected, msg=format_error)
    assert messages == [default]
    assert str(formatted.value) == "values: " + default

    for text in ("custom message", ""):
        with pytest.raises(AssertionError) as failure:
            torch.testing.assert_close(actual, expected, msg=text)
        assert str(failure.value) == text

    error = LookupError("formatting failed")

    def broken(message):
        raise error

    with pytest.raises(LookupError) as raised:
        torch.testing.assert_close(actual, expected, msg=broken)
    assert raised.value is error


def test_assert_close_validates_tolerance_pair_before_calling_msg():
    called = []

    def make_msg(default):
        called.append(default)
        return f"custom: {default}"

    with pytest.raises(ValueError, match="rtol.*atol"):
        torch.testing.assert_close(
            torch.ones(2, dtype=torch.float32),
            torch.ones(2, dtype=torch.int64),
            rtol=0.0,
            msg=make_msg,
        )
    assert called == []
