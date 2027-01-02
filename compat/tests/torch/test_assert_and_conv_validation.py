import pytest
import torch
import torch.nn.functional as F


def test_torch_assert_bool_fastpath_and_override():
    torch._assert(True, "should pass")
    with pytest.raises(AssertionError, match="expected failure"):
        torch._assert(False, "expected failure")

    # Monkeypatching torch.overrides.has_torch_function must invalidate the bool fast path.
    orig_has = torch.overrides.has_torch_function
    orig_handle = torch.overrides.handle_torch_function
    calls = []
    torch.overrides.has_torch_function = lambda args: (calls.append(("has", args)) or True)
    torch.overrides.handle_torch_function = lambda fn, types, *args, **kwargs: (
        calls.append(("handle", args)) or "intercepted"
    )
    try:
        assert torch._assert(True, "ok") == "intercepted"
    finally:
        torch.overrides.has_torch_function = orig_has
        torch.overrides.handle_torch_function = orig_handle
    assert calls == [("has", (True,)), ("handle", (True, "ok"))]

    # Custom __torch_function__ objects still dispatch normally.
    class CustomCond:
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return ("custom", args[1])

    assert torch._assert(CustomCond(), "custom msg") == ("custom", "custom msg")


def test_conv2d_tuple_validation_fastpath_errors():
    x = torch.randn(2, 4, 5, 5)
    w = torch.randn(4, 1, 3, 3)

    with pytest.raises(RuntimeError, match="dilation should be greater than zero"):
        F.conv2d(x, w, dilation=(1, 0), padding=(1, 1), groups=4)
    with pytest.raises(RuntimeError, match="negative padding is not supported"):
        F.conv2d(x, w, dilation=(1, 1), padding=(0, -1), groups=4)
    x_zero = torch.empty(2, 4, 0, 5)
    with pytest.raises(RuntimeError, match="Only zero batch or zero channel inputs are supported"):
        F.conv2d(x_zero, w, dilation=(1, 1), padding=(1, 0), groups=4)
    with pytest.raises(RuntimeError, match="expected bias to be 1-dimensional"):
        F.conv2d(x, w, bias=torch.zeros(2, 2), dilation=(1, 1), padding=(1, 1), groups=4)
    with pytest.raises(RuntimeError, match="expected scalar type"):
        F.conv2d(x, w.double(), dilation=(1, 1), padding=(1, 1), groups=4)
