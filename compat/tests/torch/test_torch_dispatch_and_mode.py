"""PyTorch 2.11 wrapper and dispatch mode contracts (#19432–#19435)."""
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
from torch.utils import _python_dispatch as pd


aten = torch.ops.aten
devices = ["cpu"]
if hasattr(torch, "npu") and torch.npu.is_available():
    devices.append("npu")
elif torch.cuda.is_available():
    devices.append("cuda")


def _unwrap(value):
    if isinstance(value, Wrapper):
        return value.inner
    if isinstance(value, (list, tuple)):
        return type(value)(_unwrap(x) for x in value)
    return value


class Wrapper(torch.Tensor):
    calls = []

    def __new__(cls, inner):
        return torch.Tensor._make_wrapper_subclass(
            cls, inner.shape, strides=inner.stride(), storage_offset=inner.storage_offset(),
            dtype=inner.dtype, device=inner.device, requires_grad=False,
        )

    def __init__(self, inner):
        self.inner = inner

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        cls.calls.append((func, types))
        return cls(func(*_unwrap(args), **{k: _unwrap(v) for k, v in kwargs.items()}))


class Delegating(Wrapper):
    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **(kwargs or {}))


class Explicit(Wrapper):
    __torch_function__ = torch._C._disabled_torch_function_impl


class Other(Wrapper):
    pass


def test_dispatch_only_sentinel():
    class Ordinary(torch.Tensor):
        pass

    class Inherited(Delegating):
        __torch_dispatch__ = classmethod(Wrapper.__torch_dispatch__.__func__)

    class ViaOrdinary(Ordinary):
        __torch_dispatch__ = classmethod(Wrapper.__torch_dispatch__.__func__)

    x = torch.ones(2)
    has_tf = torch.overrides.has_torch_function
    assert Wrapper.__torch_function__ is torch._C._disabled_torch_function_impl
    assert ViaOrdinary.__torch_function__ is torch._C._disabled_torch_function_impl
    assert not has_tf((Wrapper(x),))
    assert not has_tf((Explicit(x), Other(x)))
    assert has_tf((Ordinary(x),))
    assert has_tf((Delegating(x),))
    assert has_tf((Inherited(x),))
    assert Inherited.__torch_function__.__func__ is Delegating.__torch_function__.__func__


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("cls", [Wrapper, Delegating, Explicit])
def test_wrapper_operations(device, cls):
    x = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    w = cls(x)
    cases = [
        (lambda t: t + 1, aten.add.Tensor),
        (lambda t: torch.add(t, 1), aten.add.Tensor),
        (lambda t: t.add(x, alpha=2), aten.add.Tensor),
        (lambda t: torch.add(x, t), aten.add.Tensor),
        (lambda t: t * 2, aten.mul.Tensor),
        (lambda t: torch.mul(t, 2), aten.mul.Tensor),
        (lambda t: torch.mul(t, x), aten.mul.Tensor),
        (lambda t: t @ x.t(), aten.mm.default),
        (torch.ones_like, aten.ones_like.default),
        (torch.zeros_like, aten.zeros_like.default),
        (lambda t: torch.ones_like(t, dtype=torch.int32), aten.ones_like.default),
        (lambda t: t.sum(), aten.sum.default),
        (torch.sum, aten.sum.default),
        (lambda t: t.sum(1), aten.sum.dim_IntList),
        (lambda t: torch.sum(t, dim=0, keepdim=True), aten.sum.dim_IntList),
        (lambda t: torch.cat([t, t]), aten.cat.default),
        (lambda t: torch.stack([t, t]), aten.stack.default),
        (lambda t: torch.cat((x, t), dim=1), aten.cat.default),
        (lambda t: torch.stack((x, t), dim=1), aten.stack.default),
    ]
    for fn, op in cases:
        expected = fn(x)
        Wrapper.calls.clear()
        result = fn(w)
        assert Wrapper.calls == [(op, (cls,))]
        assert type(result) is cls
        assert result.device.type == result.inner.device.type == device
        assert result.shape == expected.shape
        assert result.dtype == expected.dtype
        assert result.inner.tolist() == expected.tolist()


def test_handler_order_and_fallthrough():
    class Reject(Wrapper):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            cls.calls.append(("reject", types))
            return NotImplemented

    x = torch.ones(2)
    w, p, r = Delegating(x), Other(x), Reject(x)
    Wrapper.calls.clear()
    result = w + p
    assert type(result) is Delegating
    assert Wrapper.calls == [(aten.add.Tensor, (Delegating, Other))]
    Wrapper.calls.clear()
    assert (Wrapper(x) + r).inner.tolist() == [2, 2]
    assert Wrapper.calls == [
        ("reject", (Reject, Wrapper)), (aten.add.Tensor, (Reject, Wrapper)),
    ]
    with pytest.raises(TypeError, match=r"Multiple dispatch failed for 'torch\._ops\.aten\.clone\.default'.*NotImplemented"):
        r.clone()


@pytest.mark.parametrize("bad", ["not-a-tensor", 42])
def test_invalid_return(bad):
    class Invalid(Wrapper):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            return bad

    with pytest.raises(RuntimeError, match=f"Unable to cast {bad} to Tensor"):
        Invalid(torch.ones(2)).clone()


def test_undefined_tensor_return():
    class Undefined(Wrapper):
        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            return None

    assert Undefined(torch.ones(2)).clone() is None


class Recorder(pd.TorchDispatchMode):
    def __init__(self, log):
        super().__init__()
        self.log = log

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.log.append((self, func, types, pd._get_current_dispatch_mode()))
        return func(*args, **kwargs)


@pytest.mark.parametrize("device", devices)
def test_mode_nested_and_cached_operators(device):
    log = []
    outer, inner = Recorder(log), Recorder(log)
    add, ones = torch.add, torch.ones
    with outer, inner:
        assert pd._get_current_dispatch_mode() is inner
        assert pd._get_current_dispatch_mode_stack() == [outer, inner]
        assert pd._len_torch_dispatch_stack() == 2
        assert pd.is_in_torch_dispatch_mode() and pd.any_torch_dispatch_mode_on_stack()
        x = ones(2, device=device)
        y = add(x, x) + 1
        z = torch.stack([torch.cat([x, y]), torch.zeros(4, device=device)]).sum(dim=1)
    assert z.device.type == device
    assert z.tolist() == [8, 0]
    assert log == [
        entry
        for op in (aten.ones.default, aten.add.Tensor, aten.add.Tensor, aten.cat.default,
                   aten.zeros.default, aten.stack.default, aten.sum.dim_IntList)
        for entry in ((inner, op, (), outer), (outer, op, (), None))
    ]
    assert pd._get_current_dispatch_mode() is None
    assert pd._len_torch_dispatch_stack() == 0
    assert not pd.is_in_torch_dispatch_mode()


def test_mode_disable_and_exception_restoration():
    log = []
    mode = Recorder(log)
    with pytest.raises(RuntimeError, match="boom"):
        with mode:
            with pd._disable_current_modes():
                assert pd._get_current_dispatch_mode_stack() == []
                assert not pd.any_torch_dispatch_mode_on_stack()
                torch.ones(2)
            assert pd._get_current_dispatch_mode() is mode
            torch.ones(2)
            raise RuntimeError("boom")
    assert log == [(mode, aten.ones.default, (), None)]
    assert pd._get_current_dispatch_mode_stack() == []


def test_mode_replacement_thread_isolation_and_wrapper_redispatch():
    class Replace(pd.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func is aten.add.Tensor
            assert types == (Wrapper,)
            assert pd._get_current_dispatch_mode() is None
            assert pd.is_in_torch_dispatch_mode()
            return aten.mul.Tensor(*args)

    w = Wrapper(torch.ones(2))
    Wrapper.calls.clear()
    with Replace():
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(pd._get_current_dispatch_mode).result() is None
        result = w + 4
    assert result.inner.tolist() == [4, 4]
    assert Wrapper.calls == [(aten.mul.Tensor, (Wrapper,))]


def test_ordinary_subclass_is_not_a_dispatch_handler():
    class Ordinary(torch.Tensor):
        pass

    x = torch.ones(2)
    Wrapper.calls.clear()
    with torch._C.DisableTorchFunctionSubclass():
        torch.mul(Wrapper(x), Ordinary(x))
    assert Wrapper.calls == [(aten.mul.Tensor, (Wrapper,))]


def test_mode_arguments_and_redispatch():
    calls = []

    class Inspect(pd.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args, kwargs):
            calls.append((func, args, kwargs))
            return func(*args, **kwargs)

    with Inspect():
        x = torch.ones(2, 3)
        y = torch.zeros_like(x, dtype=torch.int32)
        x.sum(1, keepdim=True)
        x.view(-1)
        torch.relu(x)
        x @ x.t()
        torch.mul(x, 2)
        x.clone()
        torch.tensor([1.0])
    assert [f for f, _, _ in calls] == [
        aten.ones.default, aten.zeros_like.default, aten.sum.dim_IntList,
        aten.view.default, aten.relu.default, aten.t.default, aten.mm.default,
        aten.mul.Tensor, aten.clone.default, aten.lift_fresh.default,
    ]
    assert calls[0][1] == ([2, 3],)
    assert calls[0][2] == {"device": torch.device("cpu"), "pin_memory": False}
    assert calls[1][2] == {"dtype": torch.int32, "pin_memory": False}
    assert y.tolist() == [[0, 0, 0], [0, 0, 0]]
    assert calls[2][1][1:] == ([1], True)


def test_callback_exception_restores_mode():
    class Fail(pd.TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args, kwargs):
            raise ValueError("from callback")

    with Fail() as mode:
        with pytest.raises(ValueError, match="from callback"):
            torch.ones(2)
        assert pd._get_current_dispatch_mode() is mode
    assert pd._get_current_dispatch_mode_stack() == []
