"""Contract tests for torch.frac, Tensor.frac, torch.frac_, and Tensor.frac_."""

import warnings
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _inp(device="cpu", dtype=torch.float32):
    return torch.tensor([1.5, -1.5, 0.25, -0.0], dtype=dtype, device=device)


def _expected_tensor_type_tag(dtype, device):
    if dtype == torch.bfloat16:
        return "CUDABFloat16Type" if device == "cuda" else "CPUBFloat16Type"
    prefix = "torch.cuda." if device == "cuda" else "torch."
    suffix = {
        torch.float32: "FloatTensor",
        torch.float64: "DoubleTensor",
        torch.float16: "HalfTensor",
    }[dtype]
    return f"{prefix}{suffix}"


def _assert_exact_error(fn, exc_type, expected_msg):
    with pytest.raises(exc_type) as info:
        fn()
    assert type(info.value) is exc_type, (
        f"Expected exact {exc_type.__name__}, got {type(info.value).__name__}: {info.value}"
    )
    assert str(info.value) == expected_msg


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16]
)
def test_frac_floating_values_all_entry_points(device, dtype):
    expected = [0.5, -0.5, 0.25, 0.0]

    for res in (
        torch.frac(_inp(device, dtype)),
        torch.frac(input=_inp(device, dtype)),
        _inp(device, dtype).frac(),
    ):
        assert res.dtype == dtype
        assert res.device.type == device
        assert not res.requires_grad
        assert res.detach().cpu().float().tolist() == expected

    out = torch.full((4,), -7.0, dtype=dtype, device=device)
    ret = torch.frac(_inp(device, dtype), out=out)
    assert ret is out
    assert out.detach().cpu().float().tolist() == expected

    x1 = _inp(device, dtype)
    assert torch.frac_(x1) is x1
    assert x1.detach().cpu().float().tolist() == expected

    x2 = _inp(device, dtype)
    assert torch.frac_(input=x2) is x2
    assert x2.detach().cpu().float().tolist() == expected

    x3 = _inp(device, dtype)
    assert x3.frac_() is x3
    assert x3.detach().cpu().float().tolist() == expected


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype,label",
    [
        (torch.int64, "Long"),
        (torch.uint8, "Byte"),
        (torch.bool, "Bool"),
        (torch.complex64, "ComplexFloat"),
    ],
)
def test_frac_unsupported_dtypes(device, dtype, label):
    if dtype == torch.bool:
        t = torch.tensor([True, False], dtype=dtype, device=device)
    elif dtype == torch.complex64:
        t = torch.tensor([1.5 + 2.5j, -1.5 - 0.5j], dtype=dtype, device=device)
    else:
        t = torch.tensor([1, 2], dtype=dtype, device=device)
    expected = f'"frac_{device}" not implemented for {label!r}'
    for fn in (
        lambda: torch.frac(t),
        lambda: t.frac(),
        lambda: torch.frac_(t.clone()),
        lambda: t.clone().frac_(),
    ):
        _assert_exact_error(fn, NotImplementedError, expected)


@pytest.mark.parametrize("device", _devices())
def test_frac_out_validation_and_resize(device):
    x = torch.tensor([-1.25, 1.25, 3.0], device=device)
    out_empty = torch.empty(0, device=device)
    assert torch.frac(x, out=out_empty) is out_empty
    assert out_empty.detach().cpu().tolist() == [-0.25, 0.25, 0.0]

    out_big = torch.empty(5, device=device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert torch.frac(x, out=out_big) is out_big
    assert any("resized" in str(w.message) for w in caught)
    assert tuple(out_big.shape) == (3,)

    _assert_exact_error(
        lambda: torch.frac(x, out=torch.zeros(3, dtype=torch.int64, device=device)),
        RuntimeError,
        "Found dtype Long but expected Float",
    )


@pytest.mark.parametrize("device", _devices())
def test_tensor_frac_rejects_all_args_and_out_kwarg(device):
    x = _inp(device)
    sentinel = torch.full((4,), -7.0, device=device)

    _assert_exact_error(
        lambda: x.frac(out=sentinel),
        TypeError,
        "TensorBase.frac() takes no keyword arguments",
    )
    assert sentinel.detach().cpu().tolist() == [-7.0, -7.0, -7.0, -7.0]

    _assert_exact_error(
        lambda: x.frac(out=None),
        TypeError,
        "TensorBase.frac() takes no keyword arguments",
    )
    _assert_exact_error(
        lambda: x.frac(out=1),
        TypeError,
        "TensorBase.frac() takes no keyword arguments",
    )
    _assert_exact_error(
        lambda: x.frac(foo=1),
        TypeError,
        "TensorBase.frac() takes no keyword arguments",
    )
    _assert_exact_error(
        lambda: x.frac(1, foo=1),
        TypeError,
        "TensorBase.frac() takes no keyword arguments",
    )
    _assert_exact_error(
        lambda: x.frac(1),
        TypeError,
        "TensorBase.frac() takes no arguments (1 given)",
    )
    _assert_exact_error(
        lambda: x.frac(1, 2),
        TypeError,
        "TensorBase.frac() takes no arguments (2 given)",
    )


@pytest.mark.parametrize("device", _devices())
def test_module_and_method_argument_errors(device):
    assert hasattr(torch, "frac_")
    x = _inp(device)
    buf = torch.empty(4, device=device)

    # Module-level torch.frac
    _assert_exact_error(
        lambda: torch.frac(),
        TypeError,
        'frac() missing 1 required positional arguments: "input"',
    )
    _assert_exact_error(
        lambda: torch.frac(out=buf),
        TypeError,
        'frac() missing 1 required positional arguments: "input"',
    )
    _assert_exact_error(
        lambda: torch.frac(foo=1),
        TypeError,
        'frac() missing 1 required positional arguments: "input"',
    )
    _assert_exact_error(
        lambda: torch.frac(x, input=x),
        TypeError,
        "frac() got multiple values for argument 'input'",
    )
    _assert_exact_error(
        lambda: torch.frac(x, input=x, foo=1),
        TypeError,
        "frac() got multiple values for argument 'input'",
    )
    _assert_exact_error(
        lambda: torch.frac(x, foo=1),
        TypeError,
        "frac() got an unexpected keyword argument 'foo'",
    )
    _assert_exact_error(
        lambda: torch.frac(x, dtype=torch.float32),
        TypeError,
        "frac() got an unexpected keyword argument 'dtype'",
    )
    _assert_exact_error(
        lambda: torch.frac(x, out=buf, foo=1),
        TypeError,
        "frac() got an unexpected keyword argument 'foo'",
    )
    _assert_exact_error(
        lambda: torch.frac(x, buf),
        TypeError,
        "frac() takes 1 positional argument but 2 were given",
    )
    _assert_exact_error(
        lambda: torch.frac(x, buf, buf),
        TypeError,
        "frac() takes 1 positional argument but 3 were given",
    )
    _assert_exact_error(
        lambda: torch.frac(x, buf, foo=1),
        TypeError,
        "frac() takes 1 positional argument but 2 were given",
    )
    _assert_exact_error(
        lambda: torch.frac([1.5]),
        TypeError,
        "frac(): argument 'input' (position 1) must be Tensor, not list",
    )
    _assert_exact_error(
        lambda: torch.frac(input=[1.5]),
        TypeError,
        "frac(): argument 'input' must be Tensor, not list",
    )
    _assert_exact_error(
        lambda: torch.frac(x, out=1),
        TypeError,
        "frac(): argument 'out' must be Tensor, not int",
    )

    # Module-level torch.frac_
    _assert_exact_error(
        lambda: torch.frac_(),
        TypeError,
        'frac_() missing 1 required positional arguments: "input"',
    )
    _assert_exact_error(
        lambda: torch.frac_(x.clone(), input=x.clone()),
        TypeError,
        "frac_() got multiple values for argument 'input'",
    )
    _assert_exact_error(
        lambda: torch.frac_(x.clone(), x.clone()),
        TypeError,
        "frac_() takes 1 positional argument but 2 were given",
    )
    _assert_exact_error(
        lambda: torch.frac_(x.clone(), foo=1),
        TypeError,
        "frac_() got an unexpected keyword argument 'foo'",
    )
    _assert_exact_error(
        lambda: torch.frac_(x.clone(), out=x.clone()),
        TypeError,
        "frac_() got an unexpected keyword argument 'out'",
    )
    _assert_exact_error(
        lambda: torch.frac_([1.5]),
        TypeError,
        "frac_(): argument 'input' (position 1) must be Tensor, not list",
    )
    _assert_exact_error(
        lambda: torch.frac_(input=[1.5]),
        TypeError,
        "frac_(): argument 'input' must be Tensor, not list",
    )

    # Method Tensor.frac_ and unbound descriptors
    _assert_exact_error(
        lambda: x.clone().frac_(1),
        TypeError,
        "TensorBase.frac_() takes no arguments (1 given)",
    )
    _assert_exact_error(
        lambda: x.clone().frac_(1, 2),
        TypeError,
        "TensorBase.frac_() takes no arguments (2 given)",
    )
    _assert_exact_error(
        lambda: x.clone().frac_(foo=1),
        TypeError,
        "TensorBase.frac_() takes no keyword arguments",
    )
    _assert_exact_error(
        lambda: x.clone().frac_(out=x),
        TypeError,
        "TensorBase.frac_() takes no keyword arguments",
    )
    _assert_exact_error(
        lambda: x.clone().frac_(1, foo=1),
        TypeError,
        "TensorBase.frac_() takes no keyword arguments",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac(),
        TypeError,
        "unbound method TensorBase.frac() needs an argument",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac_(),
        TypeError,
        "unbound method TensorBase.frac_() needs an argument",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac(foo=1),
        TypeError,
        "unbound method TensorBase.frac() needs an argument",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac_(foo=1),
        TypeError,
        "unbound method TensorBase.frac_() needs an argument",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac([1.5]),
        TypeError,
        "descriptor 'frac' for 'torch._C.TensorBase' objects doesn't apply to a 'list' object",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac(None),
        TypeError,
        "descriptor 'frac' for 'torch._C.TensorBase' objects doesn't apply to a 'NoneType' object",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac([1.5], out=1),
        TypeError,
        "descriptor 'frac' for 'torch._C.TensorBase' objects doesn't apply to a 'list' object",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac_([1.5]),
        TypeError,
        "descriptor 'frac_' for 'torch._C.TensorBase' objects doesn't apply to a 'list' object",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac_(None),
        TypeError,
        "descriptor 'frac_' for 'torch._C.TensorBase' objects doesn't apply to a 'NoneType' object",
    )
    _assert_exact_error(
        lambda: torch.Tensor.frac_([1.5], foo=1),
        TypeError,
        "descriptor 'frac_' for 'torch._C.TensorBase' objects doesn't apply to a 'list' object",
    )


@pytest.mark.parametrize("device", _devices())
def test_frac_grad_fn_and_autograd_graph(device):
    for op in (torch.frac, lambda t: t.frac()):
        # Read grad_fn before backward AND verify it stays FracBackward0 after backward.
        x = torch.tensor([1.5, -1.5, 0.25, 2.0], device=device, requires_grad=True)
        y = op(x)
        assert y.requires_grad
        assert y.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]
        assert type(y.grad_fn).__name__ == "FracBackward0"
        assert y.grad_fn.name() == "FracBackward0"
        y.sum().backward()
        assert x.grad.detach().cpu().tolist() == [1.0, 1.0, 1.0, 1.0]
        assert type(y.grad_fn).__name__ == "FracBackward0"
        assert y.grad_fn.name() == "FracBackward0"

        # Read grad_fn ONLY after backward (graph released with retain_graph=False).
        x_post = torch.tensor([1.5, -1.5, 0.25, 2.0], device=device, requires_grad=True)
        y_post = op(x_post)
        y_post.sum().backward()
        assert x_post.grad.detach().cpu().tolist() == [1.0, 1.0, 1.0, 1.0]
        assert type(y_post.grad_fn).__name__ == "FracBackward0"
        assert y_post.grad_fn.name() == "FracBackward0"

    # Non-leaf in-place frac_ updates grad_fn to FracBackward0 and increments version,
    # both for lazy and pre-materialized tensors.
    for materialize in (False, True):
        for ip_op in (lambda t: t.frac_(), torch.frac_):
            base = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
            x = base * 2.0
            if materialize:
                _ = x.detach().cpu().tolist()
            v0 = x._version
            ret = ip_op(x)
            assert ret is x
            assert x._version == v0 + 1
            assert type(x.grad_fn).__name__ == "FracBackward0"
            assert x.grad_fn.name() == "FracBackward0"
            x.sum().backward()
            assert base.grad.detach().cpu().tolist() == [2.0, 2.0]
            assert type(x.grad_fn).__name__ == "FracBackward0"
            assert x.grad_fn.name() == "FracBackward0"

    # create_graph=True on frac
    x = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
    y = torch.frac(x)
    (g1,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    assert g1.detach().cpu().tolist() == [1.0, 1.0]
    assert g1.grad_fn is None

    # Higher-order gradient through differentiable grad_outputs
    x2 = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
    w = torch.tensor([2.0, 3.0], device=device, requires_grad=True)
    y2 = torch.frac(x2)
    (g2,) = torch.autograd.grad(y2, x2, grad_outputs=w * 2.0, create_graph=True)
    assert g2.requires_grad
    (dw,) = torch.autograd.grad(g2.sum(), w)
    assert dw.detach().cpu().tolist() == [2.0, 2.0]


@pytest.mark.parametrize("device", _devices())
def test_frac_inplace_leaf_and_view_diagnostics(device):
    for ip_op in (lambda t: t.frac_(), torch.frac_):
        x = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
        _assert_exact_error(
            lambda: ip_op(x),
            RuntimeError,
            "a leaf Variable that requires grad is being used in an in-place operation.",
        )

        x2 = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
        v = x2.view(2)
        _assert_exact_error(
            lambda: ip_op(v),
            RuntimeError,
            "a view of a leaf Variable that requires grad is being used in an in-place operation.",
        )

    # Non-leaf view in-place succeeds
    base = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
    x = base * 2.0
    y = x.view(2)
    y.frac_()
    assert not y.is_leaf
    assert x.detach().cpu().tolist() == [0.0, 0.0]
    assert y.detach().cpu().tolist() == [0.0, 0.0]
    y.sum().backward()
    assert base.grad.detach().cpu().tolist() == [2.0, 2.0]

    # no_grad / inference_mode / leaf view under no_grad all succeed and keep requires_grad=True
    x_ng = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
    with torch.no_grad():
        r_ng = x_ng.frac_()
    assert r_ng is x_ng
    assert x_ng.requires_grad
    assert x_ng.detach().cpu().tolist() == [0.5, -0.5]

    x_inf = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
    with torch.inference_mode():
        r_inf = x_inf.frac_()
    assert r_inf is x_inf
    assert x_inf.requires_grad
    assert x_inf.detach().cpu().tolist() == [0.5, -0.5]

    x_lv = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
    with torch.no_grad():
        v_lv = x_lv.view(2)
        v_lv.frac_()
    assert x_lv.requires_grad
    assert x_lv.detach().cpu().tolist() == [0.5, -0.5]
    assert v_lv.detach().cpu().tolist() == [0.5, -0.5]


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16]
)
def test_frac_inplace_saved_for_backward_diagnostic(device, dtype):
    tag = _expected_tensor_type_tag(dtype, device)
    expected_msg = (
        "one of the variables needed for gradient computation has been modified "
        f"by an inplace operation: [{tag} [2]], which is output 0 of FracBackward0, "
        "is at version 1; expected version 0 instead. Hint: enable anomaly detection "
        "to find the operation that failed to compute its gradient, with "
        "torch.autograd.set_detect_anomaly(True, check_nan=False)."
    )

    for run_bwd in (
        lambda loss, b: loss.backward(),
        lambda loss, b: torch.autograd.grad(loss, b),
    ):
        base = torch.tensor([1.5, -1.5], dtype=dtype, device=device, requires_grad=True)
        x = base * 2.0
        y = x * x
        x.frac_()
        _assert_exact_error(lambda: run_bwd(y.sum(), base), RuntimeError, expected_msg)
        assert base.grad is None
        assert x.detach().cpu().float().tolist() == [0.0, 0.0]


@pytest.mark.parametrize("device", _devices())
def test_frac_inplace_saved_exp_control(device):
    base = torch.tensor([1.5, -1.5], device=device, requires_grad=True)
    x = base * 2.0
    z = torch.frac(x.exp())
    x.frac_()
    z.sum().backward()
    assert x.detach().cpu().tolist() == [0.0, 0.0]
    assert base.grad is not None
    torch.testing.assert_close(
        base.grad.detach().cpu(),
        torch.tensor([40.17107391357422, 0.09957413375377655]),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("device", _devices())
def test_frac_torch_function_and_dispatch_mode(device):
    events = []

    class Rec(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            if getattr(func, "__name__", None) == "__get__":
                raise AssertionError(f"metadata read before __torch_function__: {func}")
            events.append(func)
            return super().__torch_function__(func, types, args, kwargs or {})

    base = _inp(device)
    s = base.as_subclass(Rec)

    events.clear()
    out1 = torch.frac(s)
    assert events == [torch.frac]
    assert type(out1) is Rec
    assert out1.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]

    events.clear()
    out2 = s.frac()
    assert events == [torch.Tensor.frac]
    assert type(out2) is Rec
    assert out2.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]

    s3 = base.clone().as_subclass(Rec)
    events.clear()
    out3 = torch.frac_(s3)
    assert events == [torch.frac_]
    assert out3 is s3
    assert s3.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]

    s4 = base.clone().as_subclass(Rec)
    events.clear()
    out4 = s4.frac_()
    assert events == [torch.Tensor.frac_]
    assert out4 is s4
    assert s4.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]

    # TorchDispatchMode
    aten_events = []

    class RecDispatch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            aten_events.append(str(func))
            return func(*args, **(kwargs or {}))

    with RecDispatch():
        r1 = torch.frac(base)
        r2 = base.frac()
        t1 = base.clone()
        r3 = torch.frac_(t1)
        t2 = base.clone()
        r4 = t2.frac_()
        buf = torch.empty_like(base)
        r5 = torch.frac(base, out=buf)

    assert r1.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]
    assert r2.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]
    assert r3 is t1 and t1.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]
    assert r4 is t2 and t2.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]
    assert r5 is buf and buf.detach().cpu().tolist() == [0.5, -0.5, 0.25, 0.0]
    assert any(e.endswith("aten.frac.default") for e in aten_events)
    assert any(e.endswith("aten.frac_.default") for e in aten_events)
