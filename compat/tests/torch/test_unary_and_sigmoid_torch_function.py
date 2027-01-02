"""Regression tests for torch.* unary ops and F.sigmoid/F.tanh __torch_function__ dispatch."""

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode


CORE_UNARY_OPS = (
    "abs", "acos", "asin", "atan", "ceil", "cos", "cosh", "erf", "exp",
    "exp2", "expm1", "floor", "lgamma", "log", "log1p", "log2", "neg",
    "negative", "reciprocal", "relu", "rsqrt", "sigmoid", "sign", "sin",
    "sinh", "sqrt", "square", "tan", "tanh", "trunc",
)

SIBLING_UNARY_OPS = (
    "absolute", "acosh", "asinh", "atanh", "deg2rad", "digamma", "erfc",
    "erfinv", "frac", "i0", "isfinite", "isinf", "isnan", "isneginf",
    "isposinf", "isreal", "log10", "logit", "logical_not", "nan_to_num",
    "rad2deg", "round", "signbit", "sinc",
)


def _sample_input(name):
    if name in ("acosh",):
        return torch.full((2, 3), 1.5, dtype=torch.float32)
    return torch.full((2, 3), 0.5, dtype=torch.float32)


@pytest.mark.parametrize("name", CORE_UNARY_OPS + SIBLING_UNARY_OPS)
def test_torch_unary_delegating_subclass_single_public_event(name):
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types))
            return super().__torch_function__(func, types, args, kwargs or {})

    fn = getattr(torch, name)
    sub = _sample_input(name).as_subclass(Rec)
    events.clear()
    out = fn(sub)
    call_events = list(events)
    assert type(out) is Rec, f"torch.{name} returned {type(out).__name__}, expected Rec"
    assert len(call_events) == 1, f"torch.{name} fired {len(call_events)} events: {call_events}"
    assert call_events[0][0] is fn, f"torch.{name} dispatched {call_events[0][0]!r} instead of {fn!r}"
    assert call_events[0][1] == (Rec,)


@pytest.mark.parametrize("name", CORE_UNARY_OPS + SIBLING_UNARY_OPS)
def test_torch_unary_custom_subclass_no_prior_metadata_callback(name):
    events = []

    class Custom(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if getattr(func, "__name__", None) == "__get__":
                raise AssertionError(f"torch.{name} read tensor metadata before __torch_function__")
            events.append(func)
            return "custom:" + name

    fn = getattr(torch, name)
    sub = _sample_input(name).as_subclass(Custom)
    events.clear()
    out = fn(sub)
    assert out == "custom:" + name
    assert len(events) == 1
    assert events[0] is fn


def test_torch_unary_validation_and_dtype_contracts_after_dispatch():
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append(func)
            return super().__torch_function__(func, types, args, kwargs or {})

    bool_sub = torch.tensor([True, False]).as_subclass(Rec)
    for name in ("neg", "negative"):
        fn = getattr(torch, name)
        events.clear()
        with pytest.raises(RuntimeError, match="Negation"):
            fn(bool_sub)
        assert events == [fn]

    int_sub = torch.tensor([1, 2, 3], dtype=torch.int64).as_subclass(Rec)
    events.clear()
    out = torch.lgamma(int_sub)
    call_events = list(events)
    assert type(out) is Rec
    assert call_events == [torch.lgamma]
    assert out.as_subclass(torch.Tensor).dtype == torch.float32


def test_functional_sigmoid_and_tanh_torch_function_and_metadata():
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types))
            return super().__torch_function__(func, types, args, kwargs or {})

    class Custom(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types))
            return "custom:" + getattr(func, "__name__", "?")

    plain = torch.tensor([[-1.0, 0.0, 1.0], [2.0, -2.0, 0.5]], dtype=torch.float32)

    for name in ("sigmoid", "tanh"):
        fn = getattr(F, name)
        tensor_meth = getattr(torch.Tensor, name)
        assert fn.__name__ == name
        assert fn.__qualname__ == name
        assert fn.__module__ == "torch.nn.functional"
        assert bool(fn.__doc__)

        events.clear()
        out = fn(plain.as_subclass(Rec))
        call_events = list(events)
        assert type(out) is Rec
        assert len(call_events) == 1
        assert call_events[0][0] is tensor_meth
        assert call_events[0][1] == (Rec,)
        torch.testing.assert_close(out.as_subclass(torch.Tensor), fn(plain))

        events.clear()
        assert fn(plain.as_subclass(Custom)) == "custom:" + name
        assert len(events) == 1
        assert events[0][0] is tensor_meth

    # Also verify TorchDispatchMode sees aten.sigmoid.default / aten.tanh.default.
    aten_events = []

    class RecordDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            aten_events.append(str(func))
            return func(*args, **(kwargs or {}))

    for name in ("sigmoid", "tanh"):
        aten_events.clear()
        with RecordDispatch():
            getattr(F, name)(plain)
        assert any(f"aten.{name}.default" in ev for ev in aten_events), aten_events

    # Subclass under TorchDispatchMode must still hit Layer-1 __torch_function__ first.
    for name in ("sigmoid", "tanh"):
        fn = getattr(F, name)
        tensor_meth = getattr(torch.Tensor, name)
        events.clear()
        aten_events.clear()
        with RecordDispatch():
            out = fn(plain.as_subclass(Rec))
        assert type(out) is Rec
        assert len(events) == 1
        assert events[0][0] is tensor_meth
        torch.testing.assert_close(out.as_subclass(torch.Tensor), fn(plain))

        events.clear()
        aten_events.clear()
        with RecordDispatch():
            custom_out = fn(plain.as_subclass(Custom))
        assert custom_out == "custom:" + name
        assert len(events) == 1
        assert events[0][0] is tensor_meth
        assert aten_events == []


def test_unary_special_and_out_under_torch_dispatch_mode():
    aten_events = []

    class RecordDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            aten_events.append(str(func))
            return func(*args, **(kwargs or {}))

    x = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32)

    # torch.special.log_ndtr has no ATen signature entry; must not crash under TorchDispatchMode.
    ref_log_ndtr = torch.special.log_ndtr(x)
    aten_events.clear()
    with RecordDispatch():
        got_log_ndtr = torch.special.log_ndtr(x)
    torch.testing.assert_close(got_log_ndtr, ref_log_ndtr)

    # Unary ops whose ATen table only defines `default` (no `out` overload) must work with out=.
    for name in ("frac", "i0", "conj_physical", "logit"):
        fn = getattr(torch, name)
        ref = fn(x)
        buf = torch.empty_like(x)
        aten_events.clear()
        with RecordDispatch():
            out = fn(x, out=buf)
        assert out is buf
        torch.testing.assert_close(buf, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_unary_and_sigmoid_subclass_no_grad_dispatch():
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            events.append((func, types))
            return super().__torch_function__(func, types, args, kwargs or {})

    class Custom(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if getattr(func, "__name__", None) == "__get__":
                raise AssertionError(f"read tensor metadata before __torch_function__: {func}")
            events.append(func)
            return "cuda-custom"

    x = torch.tensor([[0.25, -0.5, 0.75], [1.25, -1.5, 0.1]], dtype=torch.float32, device="cuda")

    with torch.no_grad():
        for name in ("abs", "neg", "square", "exp", "sqrt", "log1p", "reciprocal", "relu", "sign", "trunc", "exp2", "round", "sigmoid", "cos"):
            fn = getattr(torch, name)
            sub_rec = x.as_subclass(Rec)
            events.clear()
            out = fn(sub_rec)
            call_events = list(events)
            assert type(out) is Rec, f"CUDA torch.{name} returned {type(out).__name__}"
            assert len(call_events) == 1 and call_events[0][0] is fn, f"CUDA torch.{name}: {call_events}"

            sub_custom = x.as_subclass(Custom)
            events.clear()
            assert fn(sub_custom) == "cuda-custom"
            assert events == [fn]

        for name in ("sigmoid", "tanh"):
            fn = getattr(F, name)
            tensor_meth = getattr(torch.Tensor, name)
            sub_rec = x.as_subclass(Rec)
            events.clear()
            out = fn(sub_rec)
            call_events = list(events)
            assert type(out) is Rec, f"CUDA F.{name} returned {type(out).__name__}"
            assert len(call_events) == 1 and call_events[0][0] is tensor_meth, f"CUDA F.{name}: {call_events}"

            sub_custom = x.as_subclass(Custom)
            events.clear()
            assert fn(sub_custom) == "cuda-custom"
            assert events == [tensor_meth]


def test_wrapper_subclass_torch_dispatch_without_mode():
    dispatched = []

    class Wrap(torch.Tensor):
        @staticmethod
        def __new__(cls, elem):
            return torch.Tensor._make_wrapper_subclass(
                cls, elem.shape, dtype=elem.dtype, device=elem.device
            )

        def __init__(self, elem):
            self.elem = elem

        @classmethod
        def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
            dispatched.append(str(func))
            unwrapped = tuple(a.elem if isinstance(a, Wrap) else a for a in args)
            out = func(*unwrapped, **(kwargs or {}))
            return Wrap(out) if isinstance(out, torch.Tensor) else out

    x = torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32)
    w = Wrap(x)

    for label, fn in (
        ("exp", torch.exp),
        ("sin", torch.sin),
        ("neg", torch.neg),
        ("abs", torch.abs),
        ("sqrt", torch.sqrt),
        ("square", torch.square),
        ("F.sigmoid", F.sigmoid),
        ("F.tanh", F.tanh),
    ):
        dispatched.clear()
        out = fn(w)
        assert type(out) is Wrap, f"{label} returned {type(out).__name__}, expected Wrap"
        assert len(dispatched) >= 1, f"{label} bypassed __torch_dispatch__ outside TorchDispatchMode"
        torch.testing.assert_close(out.elem, fn(x))
