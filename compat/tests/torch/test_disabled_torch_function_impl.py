"""torch._C._disabled_torch_function_impl runs a function with dispatch off."""

import sys

import pytest
import torch


def _overrides():
    return sys.modules["torch.overrides"]


class _Hooked:
    """A tensor-like whose hook intercepts every call."""

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        return "hooked"


class _OptedOut:
    """Uses the disabled implementation as its hook, as nn.Parameter does."""

    __torch_function__ = torch._C._disabled_torch_function_impl


class _Delegating:
    """A hook that records the call, then delegates with unchanged arguments."""

    calls = []

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        cls.calls.append(func)
        return torch._C._disabled_torch_function_impl(func, types, args, kwargs)


def _dispatching(x):
    overrides = _overrides()
    if overrides.has_torch_function((x,)):
        return overrides.handle_torch_function(_dispatching, (x,), x)
    return "plain"


def test_disabled_torch_function_impl_calls_with_args_and_kwargs():
    calls = []

    def function(value, *, scale):
        calls.append((value, scale))
        return value * scale

    result = torch._C._disabled_torch_function_impl(
        function, (torch.Tensor,), (3,), {"scale": 4})

    assert result == 12
    assert calls == [(3, 4)]


def test_disabled_torch_function_impl_accepts_missing_or_none_kwargs():
    def function(value=5):
        return value + 1

    assert torch._C._disabled_torch_function_impl(function, ()) == 6
    assert torch._C._disabled_torch_function_impl(function, (), (2,), None) == 3


def test_list_arguments_are_accepted_and_other_containers_rejected():
    impl = torch._C._disabled_torch_function_impl

    assert impl(lambda a, b: a + b, (), [1, 2]) == 3
    with pytest.raises(TypeError, match="List or Tuple"):
        impl(lambda *a: a, (), {"a": 1})


def test_a_type_using_the_disabled_impl_has_no_override():
    overrides = _overrides()

    assert not overrides.has_torch_function((_OptedOut(),))
    assert overrides.has_torch_function((_Hooked(),))
    assert _dispatching(_OptedOut()) == "plain"


def test_dispatch_is_off_while_the_function_runs_and_restored_after():
    overrides = _overrides()
    impl = torch._C._disabled_torch_function_impl
    hooked = (_Hooked(),)

    assert impl(overrides.has_torch_function, (), (hooked,)) is False
    nested = impl(lambda: (impl(overrides.has_torch_function, (), (hooked,)),
                           overrides.has_torch_function(hooked)), ())
    assert nested == (False, False)
    assert overrides.has_torch_function(hooked)


def test_dispatch_is_restored_after_the_function_raises():
    def fail():
        raise ValueError("boom")

    with pytest.raises(ValueError, match="boom"):
        torch._C._disabled_torch_function_impl(fail, ())
    assert _overrides().has_torch_function((_Hooked(),))


def test_a_delegating_hook_runs_once_instead_of_recursing():
    _Delegating.calls.clear()

    assert _dispatching(_Delegating()) == "plain"
    assert _Delegating.calls == [_dispatching]


def test_cat_dispatches_only_while_dispatch_is_on():
    assert torch.cat([_Hooked()]) == "hooked"
    with pytest.raises((TypeError, AttributeError)):
        torch._C._disabled_torch_function_impl(torch.cat, (), ([_Hooked()],))


def test_parameter_and_buffer_expose_disabled_torch_function_impl():
    overrides = _overrides()
    impl = torch._C._disabled_torch_function_impl
    param = torch.nn.Parameter(torch.randn(2, 3))
    buf = torch.nn.Buffer(torch.randn(2, 3))

    assert torch.nn.Parameter.__torch_function__ is impl
    assert param.__torch_function__ is impl
    assert torch.nn.Buffer.__torch_function__ is impl
    assert buf.__torch_function__ is impl
    assert not overrides.has_torch_function((param,))
    assert not overrides.has_torch_function((buf,))


def test_parameter_subclass_super_torch_function_delegates_linear():
    calls = []

    class _VLLMStyleParameter(torch.nn.Parameter):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append(func)
            if kwargs is None:
                kwargs = {}
            return super().__torch_function__(func, types, args, kwargs)

    weight = _VLLMStyleParameter(torch.ones(2, 3), requires_grad=False)
    x = torch.ones(4, 3)
    out = torch.nn.functional.linear(x, weight)
    assert len(calls) == 1
    assert tuple(out.shape) == (4, 2)
    assert float(out.sum().item()) == 24.0


def test_buffer_subclass_super_torch_function_delegates_once():
    calls = []

    class _CustomBuffer(torch.nn.Buffer):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append(func)
            if kwargs is None:
                kwargs = {}
            return super().__torch_function__(func, types, args, kwargs)

    buf = _CustomBuffer(torch.ones(4, 3))
    out = torch.add(buf, 2.0)
    assert len(calls) == 1
    assert tuple(out.shape) == (4, 3)
    assert float(out.sum().item()) == 36.0


def test_varlen_sdpa_accepts_torch_int32_metadata_on_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    with torch.no_grad():
        q = torch.ones((24, 4, 64), dtype=torch.bfloat16, device="cuda")
        k = torch.ones((24, 4, 64), dtype=torch.bfloat16, device="cuda")
        v = torch.ones((24, 4, 64), dtype=torch.bfloat16, device="cuda")
        cu = torch.tensor([0, 8, 24], dtype=torch.int32, device="cuda")
        try:
            out = torch.nn.functional.varlen_scaled_dot_product_attention(
                q, k, v, cu_seqlens_q=cu, max_seqlen_q=16, is_causal=True,
            )
        except NotImplementedError:
            pytest.skip("cuDNN 9 varlen SDPA unavailable on this stack")
        assert tuple(out.shape) == (24, 4, 64)
        assert abs(float(out.float().mean().item()) - 1.0) < 1e-2
