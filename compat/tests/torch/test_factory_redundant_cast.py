"""Factory casts must convert a dtype, rather than re-enter an unchanged cast.

Observe real Tensor.cast calls while preserving their implementation. Native
factories may themselves cast intermediate values; only the compatibility
constructor's final cast is subject to the no-redundant-call contract.
"""

import os
import sys

import numpy as np
import pytest


@pytest.fixture
def runtime():
    import jittor as jt
    import torch
    device = os.environ.get("JITTOR_FACTORY_TEST_DEVICE", "cpu")
    assert device in ("cpu", "cuda")
    if device == "cuda":
        from _helpers import capability
        if not capability.check_accelerator("cuda", backend=jt).enabled:
            pytest.skip("accelerator prerequisite: real CUDA required")
    previous = torch.get_default_dtype()
    with jt.flag_scope(use_cuda=int(device == "cuda"), auto_flush_ops=0):
        torch.set_default_dtype(torch.float32)
        try:
            yield jt, torch, device
        finally:
            torch.set_default_dtype(previous)


@pytest.fixture
def cast_calls(runtime, monkeypatch):
    _, torch, _ = runtime
    from jittor._core.dtypes import dtype_name
    original = torch.Tensor.cast
    calls = []

    def observed(value, target, *args, **kwargs):
        caller = sys._getframe(1)
        if caller.f_code.co_name == "_constructor_adapter":
            calls.append((dtype_name(value.dtype), dtype_name(target)))
        return original(value, target, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cast", observed)
    return calls


_FACTORIES = (
    "zeros", "ones", "empty", "full", "rand", "randn", "zeros_like",
    "ones_like", "full_like", "rand_like", "randn_like",
    "arange", "randint", "randperm", "normal",
)


def _construct(torch, name, device, dtype, source=None, **kwargs):
    kwargs.update(dtype=dtype, device=device)
    if name.endswith("_like"):
        args = (source, 3) if name == "full_like" else (source,)
    elif name == "full":
        args = ((2, 3), 3)
    elif name == "arange":
        args = (1, 7)
    elif name == "randint":
        args = (1, 7, (2, 3))
    elif name == "randperm":
        args = (6,)
    elif name == "normal":
        args = (3., 0., (2, 3))
    else:
        args = ((2, 3),)
    return getattr(torch, name)(*args, **kwargs)


def _assert_values(value, name):
    if name in ("empty", "empty_like"):
        value.fill_(7)
        np.testing.assert_array_equal(value.numpy(), np.full((2, 3), 7))
        return
    actual = value.numpy()
    assert np.isfinite(actual).all()
    if name.startswith("zeros"):
        np.testing.assert_array_equal(actual, np.zeros((2, 3)))
    elif name.startswith("ones"):
        np.testing.assert_array_equal(actual, np.ones((2, 3)))
    elif name.startswith("full") or name == "normal":
        np.testing.assert_array_equal(actual, np.full((2, 3), 3))
    elif name == "arange":
        np.testing.assert_array_equal(actual, np.arange(1, 7))
    elif name == "randperm":
        np.testing.assert_array_equal(np.sort(actual), np.arange(6))
    elif name == "randint":
        assert ((actual >= 1) & (actual < 7)).all()
    elif name in ("rand", "rand_like"):
        assert ((actual >= 0) & (actual < 1)).all()


@pytest.mark.parametrize("name", _FACTORIES)
@pytest.mark.parametrize("wide", [False, True])
def test_explicit_dtype_skips_redundant_constructor_cast(runtime, cast_calls, name, wide):
    _, torch, device = runtime
    integer = name in ("arange", "randint", "randperm")
    dtype = (torch.int64 if wide else torch.int32) if integer else (
        torch.float64 if wide else torch.float32)
    source = torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=dtype, device=device)
    cast_calls.clear()
    result = _construct(torch, name, device, dtype, source)
    observed = list(cast_calls)
    assert result.dtype is dtype
    assert result.device.type == device
    assert not result.requires_grad
    _assert_values(result, name)
    assert not [(before, after) for before, after in observed if before == after], (
        name, observed)


@pytest.mark.parametrize("name", ["zeros", "ones", "empty", "rand", "randn"])
def test_default_dtype_is_read_each_call(runtime, cast_calls, name):
    _, torch, device = runtime
    retained = []
    all_calls = []
    for dtype in (torch.float64, torch.float32, torch.float64):
        torch.set_default_dtype(dtype)
        cast_calls.clear()
        value = getattr(torch, name)((2, 3), device=device)
        observed = list(cast_calls)
        assert value.dtype is dtype and value.device.type == device
        _assert_values(value, name)
        retained.append(value)
        all_calls.extend(observed)
    assert [value.dtype for value in retained] == [torch.float64, torch.float32, torch.float64]
    assert not [(before, after) for before, after in all_calls if before == after]


@pytest.mark.parametrize("name", ["zeros_like", "ones_like", "full_like"])
def test_like_inheritance_and_requested_conversion(runtime, cast_calls, name):
    _, torch, device = runtime
    source = torch.tensor([[1., 2., 3.], [4., 5., 6.]], dtype=torch.float64,
                          device=device, requires_grad=True)
    torch.set_default_dtype(torch.float32)
    args = (source, 3) if name == "full_like" else (source,)
    inherited = getattr(torch, name)(*args)
    assert inherited.dtype is torch.float64
    assert inherited.device.type == device and not inherited.requires_grad
    cast_calls.clear()
    result = _construct(torch, name, device, torch.float32, source)
    observed = list(cast_calls)
    assert result.dtype is torch.float32 and result.device.type == device
    _assert_values(result, name)
    if name == "ones_like":
        assert ("float64", "float32") in observed, "native ones_like cannot receive dtype"
    assert source.dtype is torch.float64 and source.requires_grad
    np.testing.assert_array_equal(source.numpy(), [[1., 2., 3.], [4., 5., 6.]])


@pytest.mark.parametrize("name", ["ones", "full", "rand", "randn"])
def test_factory_leaf_and_gradient_survive_cast_elision(runtime, name):
    _, torch, device = runtime
    with torch.no_grad():
        value = _construct(torch, name, device, torch.float64, requires_grad=True)
    assert value.requires_grad and value.is_leaf
    assert value.dtype is torch.float64 and value.device.type == device
    (value * 3).sum().backward()
    assert value.grad.dtype is torch.float64 and value.grad.device.type == device
    np.testing.assert_array_equal(value.grad.numpy(), np.full((2, 3), 3))


def test_accepts_dtype_does_not_guarantee_native_result_dtype(runtime, cast_calls):
    _, torch, device = runtime
    # normal uses dtype for its random input, but a tensor mean can promote the
    # native result again. Removing all final casts loses the requested dtype.
    mean = torch.tensor([1.25, 2.5], dtype=torch.float64, device=device)
    cast_calls.clear()
    result = torch.normal(mean, 0., dtype=torch.float32, device=device)
    assert result.dtype is torch.float32 and result.device.type == device
    np.testing.assert_array_equal(result.numpy(), [1.25, 2.5])
    assert ("float64", "float32") in cast_calls


def test_fractional_arange_keeps_native_conversion(runtime):
    _, torch, device = runtime
    value = torch.arange(0.25, 1.25, 0.25, dtype=torch.float64, device=device)
    assert value.dtype is torch.float64 and value.device.type == device
    np.testing.assert_array_equal(value.numpy(), [0.25, 0.5, 0.75, 1.])


@pytest.mark.parametrize("name", ["zeros", "ones", "full"])
@pytest.mark.parametrize("dtype_name", ["bool", "float16"])
def test_typed_constants_avoid_noop_cast(runtime, cast_calls, name, dtype_name):
    _, torch, device = runtime
    dtype = getattr(torch, dtype_name)
    result = _construct(torch, name, device, dtype)
    observed = list(cast_calls)
    assert result.dtype is dtype and result.device.type == device
    expected = np.full((2, 3), {"zeros": 0, "ones": 1, "full": 3}[name], dtype=dtype_name)
    np.testing.assert_array_equal(result.numpy(), expected)
    assert not [(before, after) for before, after in observed if before == after]


@pytest.mark.parametrize("name", ["tril", "triu"])
def test_tensor_factory_retains_required_cast(runtime, cast_calls, name):
    _, torch, device = runtime
    source = torch.tensor([[1.25, 2.5], [3.75, 4.]], dtype=torch.float64, device=device)
    result = getattr(torch, name)(source, dtype=torch.float32, device=device)
    assert result.dtype is torch.float32 and result.device.type == device
    expected = getattr(np, name)(np.array([[1.25, 2.5], [3.75, 4.]], dtype="float32"))
    np.testing.assert_array_equal(result.numpy(), expected)
    assert ("float64", "float32") in cast_calls


def test_like_dtype_tracks_holder_rebinding(runtime):
    jt, torch, device = runtime
    source = torch.tensor([1., 2.], dtype=torch.float32, device=device)
    first = torch.ones_like(source)
    replacement = torch.tensor([3, 4, 5], dtype=torch.int64, device=device)
    jt.Var.assign(source, replacement)
    second = torch.ones_like(source)
    assert first.dtype is torch.float32 and tuple(first.shape) == (2,)
    assert second.dtype is torch.int64 and tuple(second.shape) == (3,)
    assert first.device.type == second.device.type == device
    np.testing.assert_array_equal(first.numpy(), [1., 1.])
    np.testing.assert_array_equal(second.numpy(), [1, 1, 1])


@pytest.mark.parametrize("name", ["tril", "triu"])
def test_tensor_operation_preserves_input_gradient(runtime, name):
    _, torch, device = runtime
    source = torch.tensor([[1., 2.], [3., 4.]], device=device, requires_grad=True)
    result = getattr(torch, name)(source)
    assert result.requires_grad and not result.is_leaf
    result.sum().backward()
    expected = getattr(np, name)(np.ones((2, 2), dtype="float32"))
    np.testing.assert_array_equal(source.grad.cpu().numpy(), expected)


_COMPLEX_WARNING = getattr(
    getattr(np, "exceptions", None),
    "ComplexWarning",
    getattr(np, "ComplexWarning", UserWarning),
)


@pytest.mark.parametrize("fill,expected", [
    (1025, "int64"), (-7, "int64"), (2**60 + 17, "int64"),
    (True, "bool"), (False, "bool"), (3.75, None),
    (np.int64(9), "int64"), (np.float32(2.5), None),
])
@pytest.mark.parametrize("default_name", ["float32", "float64"])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_full_infers_scalar_dtype(runtime, fill, expected, default_name, explicit_none):
    _, torch, device = runtime
    torch.set_default_dtype(getattr(torch, default_name))
    kwargs = {"dtype": None} if explicit_none else {}
    result = torch.full((2, 3), fill, device=device, **kwargs)
    dtype_name = expected or default_name
    assert result.dtype is getattr(torch, dtype_name)
    assert result.device.type == device
    assert result.is_contiguous() and result.is_leaf and not result.requires_grad
    np.testing.assert_array_equal(result.numpy(), np.full((2, 3), fill, dtype=dtype_name))


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (2, 3)])
@pytest.mark.parametrize("spelling", ["positional", "fill_keyword", "keywords"])
def test_full_inference_preserves_shape_and_keyword_forms(runtime, shape, spelling):
    _, torch, device = runtime
    if spelling == "positional":
        result = torch.full(shape, 1025, device=device)
    elif spelling == "fill_keyword":
        result = torch.full(shape, fill_value=1025, device=device)
    else:
        result = torch.full(size=shape, fill_value=1025, device=device)
    assert tuple(result.shape) == shape
    assert result.dtype is torch.int64 and result.device.type == device
    np.testing.assert_array_equal(result.numpy(), np.full(shape, 1025, dtype="int64"))


@pytest.mark.parametrize("fill,dtype_name,expected", [
    (1025, "int32", 1025), (True, "float32", 1.),
    (3.75, "int64", 3), (7, "bool", True),
    (np.int64(9), "float64", 9.),
])
def test_full_explicit_dtype_overrides_scalar_inference(runtime, fill, dtype_name, expected):
    _, torch, device = runtime
    result = torch.full((2, 3), fill, dtype=getattr(torch, dtype_name), device=device)
    assert result.dtype is getattr(torch, dtype_name) and result.device.type == device
    np.testing.assert_array_equal(result.numpy(), np.full((2, 3), expected, dtype=dtype_name))


def test_full_inference_keeps_fresh_storage_and_view_alias(runtime):
    _, torch, device = runtime
    first = torch.full((2, 3), 1025, device=device)
    second = torch.full((2, 3), 1025, device=device)
    # Materialize both allocations before comparing their actual addresses.
    np.testing.assert_array_equal(first.numpy(), second.numpy())
    assert first.data_ptr() != second.data_ptr()
    view = first.view(-1)
    assert view.data_ptr() == first.data_ptr()
    assert first.element_size() == 8
    assert second.dtype is torch.int64 and first.dtype is torch.int64
    np.testing.assert_array_equal(view.numpy(), np.full(6, 1025, dtype="int64"))


@pytest.mark.parametrize("fill,dtype_name", [
    (7, None), (True, None), (3.75, "int64"), (7, "bool"),
])
def test_full_rejects_integral_gradients(runtime, fill, dtype_name):
    _, torch, device = runtime
    dtype = getattr(torch, dtype_name) if dtype_name else None
    with pytest.raises(RuntimeError, match="Only Tensors of floating point and complex dtype"):
        torch.full((2, 3), fill, dtype=dtype, device=device, requires_grad=True)


@pytest.mark.parametrize("args,kwargs", [
    (((2,),), {}),
    (((2,), 7), {"fill_value": 8}),
    (((2,), 7), {"unknown_option": 1}),
])
def test_full_integral_gradient_keeps_argument_binding_errors(runtime, args, kwargs):
    _, torch, device = runtime
    with pytest.raises(TypeError):
        torch.full(*args, dtype=torch.int64, device=device, requires_grad=True, **kwargs)


@pytest.mark.parametrize("default_name", ["float32", "float64"])
@pytest.mark.parametrize("fill,complex_result", [
    (np.bool_(True), False), (np.complex64(1 + 2j), False),
    (1 + 2j, True), (np.complex128(1 + 2j), True),
])
def test_full_numpy_and_complex_scalars_match_native_parser(runtime, default_name, fill, complex_result):
    _, torch, device = runtime
    torch.set_default_dtype(getattr(torch, default_name))
    if isinstance(fill, np.complex64):
        with pytest.warns(_COMPLEX_WARNING):
            result = torch.full((2, 3), fill, device=device)
        expected_value = 1.
    else:
        result = torch.full((2, 3), fill, device=device)
        expected_value = complex(fill) if complex_result else float(fill)
    expected_dtype = ("complex128" if default_name == "float64" else "complex64") if complex_result else default_name
    assert result.dtype is getattr(torch, expected_dtype)
    assert result.device.type == device
    assert result.is_leaf and not result.requires_grad
    np.testing.assert_array_equal(result.numpy(), np.full((2, 3), expected_value, dtype=expected_dtype))


@pytest.mark.parametrize("dtype_name", ["complex64", "complex128"])
@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (2, 3)])
def test_full_explicit_complex_storage(runtime, dtype_name, shape):
    _, torch, device = runtime
    first = torch.full(shape, 1.25 - .5j, dtype=getattr(torch, dtype_name), device=device, requires_grad=True)
    second = torch.full(shape, 1.25 - .5j, dtype=getattr(torch, dtype_name), device=device)
    assert first.dtype is getattr(torch, dtype_name) and first.device.type == device
    assert first.is_leaf and first.requires_grad
    expected = np.full(shape, 1.25 - .5j, dtype=dtype_name)
    np.testing.assert_array_equal(first.detach().numpy(), expected)
    np.testing.assert_array_equal(second.numpy(), expected)
    if first.numel():
        assert first.data_ptr() != second.data_ptr()


@pytest.mark.parametrize("dtype_name", ["int64", "bool", "float32", "complex64"])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_full_out_preserves_holder_alias_and_old_reader(runtime, dtype_name, noncontiguous):
    _, torch, device = runtime
    dtype = getattr(torch, dtype_name)
    out = torch.full((3, 2) if noncontiguous else (2, 3), 0, dtype=dtype, device=device)
    if noncontiguous:
        out = out.t()
    alias = out.detach()
    before = out.numpy().copy()
    old_reader = out + 1
    pointer = out.data_ptr()
    result = torch.full((2, 3), 7, out=out)
    assert result is out and result.dtype is dtype and result.device.type == device
    assert out.data_ptr() == pointer and alias.data_ptr() == pointer
    np.testing.assert_array_equal(out.numpy(), np.full((2, 3), 7, dtype=dtype_name))
    np.testing.assert_array_equal(alias.numpy(), out.numpy())
    np.testing.assert_array_equal(old_reader.numpy(), before + 1)


@pytest.mark.parametrize("dtype_name", ["int64", "bool"])
def test_full_out_integral_gradient_rejection_matches_native_write_order(runtime, dtype_name):
    _, torch, device = runtime
    out = torch.full((2, 3), 0, dtype=getattr(torch, dtype_name), device=device)
    alias = out.detach()
    pointer = out.data_ptr()
    with pytest.raises(RuntimeError, match="Only Tensors of floating point and complex dtype"):
        torch.full((2, 3), 7, out=out, requires_grad=True)
    assert out.data_ptr() == alias.data_ptr() == pointer
    np.testing.assert_array_equal(out.numpy(), np.full((2, 3), 7, dtype=dtype_name))
    np.testing.assert_array_equal(alias.numpy(), out.numpy())


def test_full_out_rejects_dtype_conflict_without_writing(runtime):
    _, torch, device = runtime
    out = torch.full((2, 3), 11, dtype=torch.int64, device=device)
    pointer = out.data_ptr()
    with pytest.raises(RuntimeError, match="dtype"):
        torch.full((2, 3), 7, out=out, dtype=torch.float32)
    assert out.data_ptr() == pointer
    np.testing.assert_array_equal(out.numpy(), np.full((2, 3), 11, dtype="int64"))


def test_full_out_trainable_leaf_is_rejected_without_writing(runtime):
    _, torch, device = runtime
    out = torch.full((2, 3), 11., device=device, requires_grad=True)
    pointer = out.data_ptr()
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        torch.full((2, 3), 7., out=out)
    assert out.data_ptr() == pointer and out.requires_grad
    np.testing.assert_array_equal(out.detach().numpy(), np.full((2, 3), 11., dtype="float32"))


def test_full_scalar_tensor_fill_preserves_value_and_infers_dtype():
    import torch
    device = os.environ.get("JITTOR_FACTORY_TEST_DEVICE", "cpu")
    out_fp = torch.full((2,), torch.tensor(1.75), device=device)
    assert out_fp.dtype is torch.float32
    np.testing.assert_allclose(out_fp.cpu().numpy(), [1.75, 1.75])

    out_kw = torch.full((2,), fill_value=torch.tensor(1.75), device=device)
    np.testing.assert_allclose(out_kw.cpu().numpy(), [1.75, 1.75])

    buf = torch.zeros((2,), dtype=torch.float32, device=device)
    torch.full((2,), torch.tensor(1.75), out=buf)
    np.testing.assert_allclose(buf.cpu().numpy(), [1.75, 1.75])

    out_i = torch.full((2,), torch.tensor(3, dtype=torch.int32), device=device)
    assert out_i.dtype is torch.int64
    np.testing.assert_array_equal(out_i.cpu().numpy(), [3, 3])

    out_b = torch.full((2,), torch.tensor(True), device=device)
    assert out_b.dtype is torch.bool
    np.testing.assert_array_equal(out_b.cpu().numpy(), [True, True])

    with pytest.raises(TypeError):
        torch.full((2,), torch.tensor([1.0]), device=device)
    with pytest.raises(TypeError):
        torch.full((2,), torch.tensor(1.5, requires_grad=True), device=device)


def test_full_out_device_spellings_and_validation_before_mutation():
    import torch
    device = os.environ.get("JITTOR_FACTORY_TEST_DEVICE", "cpu")
    out_cpu = torch.zeros((2,), dtype=torch.float32, device="cpu")
    torch.full((2,), 3.0, device="cpu:0", out=out_cpu)
    np.testing.assert_allclose(out_cpu.numpy(), [3.0, 3.0])

    if device == "cuda":
        out_cuda = torch.zeros((2,), dtype=torch.float32, device="cuda")
        torch.full((2,), 3.5, device="cuda", out=out_cuda)
        np.testing.assert_allclose(out_cuda.cpu().numpy(), [3.5, 3.5])
        torch.full((2,), 4.5, device=f"cuda:{out_cuda.device.index}", out=out_cuda)
        np.testing.assert_allclose(out_cuda.cpu().numpy(), [4.5, 4.5])
        with pytest.raises(RuntimeError):
            torch.full((2,), 5.5, device="cpu", out=out_cuda)
        np.testing.assert_allclose(out_cuda.cpu().numpy(), [4.5, 4.5])

    out_bool = torch.zeros((2,), dtype=torch.bool, device=device)
    torch.full((2,), 1j, dtype=torch.bool, out=out_bool)
    np.testing.assert_array_equal(out_bool.cpu().numpy(), [True, True])
    torch.full((2,), 0j, dtype=torch.bool, out=out_bool)
    np.testing.assert_array_equal(out_bool.cpu().numpy(), [False, False])

    out_u8 = torch.full((2,), 7, dtype=torch.uint8, device=device)
    with pytest.raises(RuntimeError, match="overflow"):
        torch.full((2,), 300, out=out_u8)
    np.testing.assert_array_equal(out_u8.cpu().numpy(), [7, 7])

    out_f = torch.full((2,), 2.0, dtype=torch.float32, device=device)
    with pytest.raises(TypeError):
        torch.full((2,), 9.0, requires_grad=1, out=out_f)
    np.testing.assert_allclose(out_f.cpu().numpy(), [2.0, 2.0])

    with pytest.raises(RuntimeError):
        torch.full((2,), 9.0, layout=torch.sparse_coo, out=out_f)
    np.testing.assert_allclose(out_f.cpu().numpy(), [2.0, 2.0])

    out_c = torch.full((2,), 1 + 2j, dtype=torch.complex64, device=device)
    with pytest.raises(TypeError):
        torch.full((2,), [1, 2], dtype=torch.complex64, out=out_c)
    np.testing.assert_allclose(out_c.cpu().numpy(), [1 + 2j, 1 + 2j])


def test_full_float_and_complex_overflow_rejected_without_mutating_out(runtime):
    _, torch, device = runtime
    ok_cases = [
        ("float16", 65504.0, 65504.0),
        ("float16", -65504.0, -65504.0),
        ("float16", float("inf"), float("inf")),
        ("float16", float("-inf"), float("-inf")),
        ("float16", float("nan"), float("nan")),
        ("bfloat16", float.fromhex("0x1.fe0000p+127"), float.fromhex("0x1.fe0000p+127")),
        ("bfloat16", float("inf"), float("inf")),
        ("bfloat16", float("nan"), float("nan")),
        ("float32", float(np.finfo(np.float32).max), float(np.finfo(np.float32).max)),
        ("float32", float("inf"), float("inf")),
        ("float32", float("nan"), float("nan")),
        ("float64", 1e308, 1e308),
        ("float64", 1.0 + 2**-50, 1.0 + 2**-50),
        ("float64", float("inf"), float("inf")),
        ("complex64", 3.4e38 + 3.4e38j, complex(np.float32(3.4e38), np.float32(3.4e38))),
        ("complex64", complex(float("inf"), 0.0), complex(float("inf"), 0.0)),
        ("complex64", complex(0.0, float("inf")), complex(0.0, float("inf"))),
        ("complex64", complex(float("nan"), 1.0), complex(float("nan"), 1.0)),
        ("complex128", 1e308 + 1e308j, 1e308 + 1e308j),
    ]
    for dtype_name, fill_val, expected in ok_cases:
        dt = getattr(torch, dtype_name)
        res = torch.full((2,), fill_val, dtype=dt, device=device)
        assert res.dtype is dt and res.device.type == device
        got = res.cpu().tolist()
        if isinstance(expected, complex):
            for elem in got:
                if np.isnan(expected.real):
                    assert np.isnan(elem.real)
                else:
                    assert elem.real == expected.real
                if np.isnan(expected.imag):
                    assert np.isnan(elem.imag)
                else:
                    assert elem.imag == expected.imag
        elif np.isnan(expected):
            assert all(np.isnan(elem) for elem in got)
        else:
            assert got == [expected, expected]

    overflow_cases = [
        ("float16", 65519.0, RuntimeError),
        ("float16", 70000.0, RuntimeError),
        ("float16", -70000.0, RuntimeError),
        ("float16", 70000, RuntimeError),
        ("float16", torch.tensor(70000.0, dtype=torch.float32, device=device), RuntimeError),
        ("bfloat16", 3.4e38, RuntimeError),
        ("bfloat16", -1e100, RuntimeError),
        ("float32", 3.4028235e38, RuntimeError),
        ("float32", 1e100, RuntimeError),
        ("float32", -1e100, RuntimeError),
        ("float32", torch.tensor(1e100, dtype=torch.float64, device=device), RuntimeError),
        ("float32", 10**400, OverflowError),
        ("float64", 10**400, OverflowError),
        ("complex64", 1e100, RuntimeError),
        ("complex64", 1e100 + 0j, RuntimeError),
        ("complex64", 1e100j, RuntimeError),
        ("complex64", -1e100j, RuntimeError),
        ("complex64", complex(float("inf"), 1e100), RuntimeError),
        ("complex64", np.complex128(1e100j), RuntimeError),
        ("complex64", torch.tensor(1e100j, dtype=torch.complex128, device=device), RuntimeError),
        ("complex128", 10**400, OverflowError),
    ]
    for dtype_name, bad_val, exc_type in overflow_cases:
        dt = getattr(torch, dtype_name)
        with pytest.raises(exc_type):
            torch.full((2,), bad_val, dtype=dt, device=device)

        out = torch.full((2,), 3, dtype=dt, device=device)
        orig = out.cpu().tolist()
        ptr = out.data_ptr()
        with pytest.raises(exc_type):
            torch.full((2,), bad_val, out=out)
        assert out.data_ptr() == ptr and out.cpu().tolist() == orig

        out_diff_shape = torch.full((3,), 3, dtype=dt, device=device)
        orig_diff = out_diff_shape.cpu().tolist()
        with pytest.raises(exc_type):
            torch.full((2, 2), bad_val, out=out_diff_shape)
        assert tuple(out_diff_shape.shape) == (3,)
        assert out_diff_shape.cpu().tolist() == orig_diff


def test_full_unsigned_and_signed_integer_bounds(runtime):
    _, torch, device = runtime
    ok_cases = [
        ("uint8", -1, 255),
        ("uint8", -128, 128),
        ("uint8", -129, 127),
        ("uint8", -255, 1),
        ("uint8", 0, 0),
        ("uint8", 255, 255),
        ("uint8", -0.0, 0),
        ("uint8", 1.9, 1),
        ("uint8", 255.0, 255),
        ("uint8", torch.tensor(-1, dtype=torch.int64, device=device), 255),
        ("uint8", torch.tensor(-255, dtype=torch.int64, device=device), 1),
        ("uint16", -1, 65535),
        ("uint16", -65535, 1),
        ("uint16", 65535, 65535),
        ("uint16", torch.tensor(-1, dtype=torch.int64, device=device), 65535),
        ("uint32", -1, (1 << 32) - 1),
        ("uint32", -((1 << 32) - 1), 1),
        ("uint32", (1 << 32) - 1, (1 << 32) - 1),
        ("uint64", -1, (1 << 64) - 1),
        ("uint64", -(1 << 63), 1 << 63),
        ("uint64", torch.tensor(-1, dtype=torch.int64, device=device), (1 << 64) - 1),
        ("int8", -128, -128),
        ("int8", 127, 127),
        ("int8", -1.9, -1),
        ("int8", 1.9, 1),
        ("int64", -(1 << 63), -(1 << 63)),
        ("int64", (1 << 63) - 1, (1 << 63) - 1),
    ]
    for dtype_name, fill_val, expected in ok_cases:
        dt = getattr(torch, dtype_name)
        res = torch.full((2,), fill_val, dtype=dt, device=device)
        assert res.dtype is dt and res.device.type == device
        assert res.cpu().tolist() == [expected, expected]
        out = torch.full((2,), 5, dtype=dt, device=device)
        assert torch.full((2,), fill_val, out=out) is out
        assert out.cpu().tolist() == [expected, expected]

    bad_cases = [
        ("uint8", -256, RuntimeError),
        ("uint8", 256, RuntimeError),
        ("uint8", -1.0, RuntimeError),
        ("uint8", -0.5, RuntimeError),
        ("uint8", 255.9, RuntimeError),
        ("uint8", float("inf"), RuntimeError),
        ("uint8", float("nan"), RuntimeError),
        ("uint8", torch.tensor(-256, dtype=torch.int64, device=device), RuntimeError),
        ("uint8", torch.tensor(-1.0, dtype=torch.float32, device=device), RuntimeError),
        ("uint16", -65536, RuntimeError),
        ("uint16", 65536, RuntimeError),
        ("uint16", -1.0, RuntimeError),
        ("uint16", torch.tensor(-1.0, dtype=torch.float32, device=device), RuntimeError),
        ("uint32", -(1 << 32), RuntimeError),
        ("uint32", 1 << 32, RuntimeError),
        ("uint32", -1.0, RuntimeError),
        ("uint64", -1.0, RuntimeError),
        ("uint64", -(1 << 63) - 1, OverflowError),
        ("uint64", 1 << 64, OverflowError),
        ("int8", -129, RuntimeError),
        ("int8", 128, RuntimeError),
        ("int8", -128.9, RuntimeError),
        ("int8", 127.9, RuntimeError),
        ("int64", 1 << 63, RuntimeError),
        ("int64", -(1 << 63) - 1, OverflowError),
    ]
    for dtype_name, bad_val, exc_type in bad_cases:
        dt = getattr(torch, dtype_name)
        with pytest.raises(exc_type):
            torch.full((2,), bad_val, dtype=dt, device=device)
        out = torch.full((2,), 9, dtype=dt, device=device)
        orig = out.cpu().tolist()
        ptr = out.data_ptr()
        with pytest.raises(exc_type):
            torch.full((2,), bad_val, out=out)
        assert out.data_ptr() == ptr and out.cpu().tolist() == orig


@pytest.mark.parametrize("shape", [(), (0,), (2, 0, 3), (2, 3)])
@pytest.mark.parametrize("fill_kind", ["2p63", "2p63_plus_17", "max", "scalar_tensor"])
def test_full_uint64_above_int64_max(runtime, cast_calls, shape, fill_kind):
    _, torch, device = runtime
    values = {
        "2p63": 1 << 63,
        "2p63_plus_17": (1 << 63) + 17,
        "max": (1 << 64) - 1,
        "scalar_tensor": (1 << 63) + 17,
    }
    expected_int = values[fill_kind]
    fill_val = (
        torch.tensor(expected_int, dtype=torch.uint64, device=device)
        if fill_kind == "scalar_tensor"
        else expected_int
    )
    cast_calls.clear()
    first = torch.full(shape, fill_val, dtype=torch.uint64, device=device)
    second = torch.full(shape, fill_val, dtype=torch.uint64, device=device)
    assert first.dtype is torch.uint64 and first.device.type == device
    assert first.is_leaf and not first.requires_grad and first.is_contiguous()
    assert not [(b, a) for b, a in cast_calls if b == a]
    expected = np.full(shape, np.uint64(expected_int), dtype=np.uint64)
    np.testing.assert_array_equal(first.cpu().numpy(), expected)
    np.testing.assert_array_equal(second.cpu().numpy(), expected)
    if first.numel():
        assert first.data_ptr() != second.data_ptr()

    out = torch.zeros(shape, dtype=torch.uint64, device=device)
    ptr = out.data_ptr()
    assert torch.full(shape, fill_val, out=out) is out
    assert out.data_ptr() == ptr
    np.testing.assert_array_equal(out.cpu().numpy(), expected)

    if shape == (2, 3):
        out_t = torch.zeros((3, 2), dtype=torch.uint64, device=device).t()
        ptr_t = out_t.data_ptr()
        assert torch.full((2, 3), fill_val, out=out_t) is out_t
        assert out_t.data_ptr() == ptr_t
        np.testing.assert_array_equal(out_t.cpu().numpy(), expected)


def test_full_numpy_complex_to_bool_parity(runtime):
    _, torch, device = runtime
    warn_cases = [
        (np.complex64(0j), False),
        (np.complex64(1j), False),
        (np.complex64(1 + 0j), True),
        (np.complex64(complex(float("nan"), 0.0)), True),
        (np.complex64(complex(0.0, float("nan"))), False),
    ]
    for val, expected in warn_cases:
        with pytest.warns(_COMPLEX_WARNING):
            res = torch.full((2,), val, dtype=torch.bool, device=device)
        assert res.dtype is torch.bool and res.device.type == device
        assert res.cpu().tolist() == [expected, expected]

        out = torch.full((2,), not expected, dtype=torch.bool, device=device)
        with pytest.warns(_COMPLEX_WARNING):
            assert torch.full((2,), val, out=out) is out
        assert out.cpu().tolist() == [expected, expected]

    for val, expected in [(np.complex128(0j), False), (np.complex128(1j), True),
                          (0j, False), (1j, True)]:
        res = torch.full((2,), val, dtype=torch.bool, device=device)
        assert res.dtype is torch.bool and res.cpu().tolist() == [expected, expected]


def test_full_rejects_numpy_uint64_above_int64_max_without_mutating_out(runtime):
    _, torch, device = runtime
    # Boundary value INT64_MAX remains accepted.
    ok = torch.full((2,), np.uint64((1 << 63) - 1), dtype=torch.uint64, device=device)
    assert ok.dtype == torch.uint64
    assert ok.tolist() == [(1 << 63) - 1, (1 << 63) - 1]

    for bad_val in (np.uint64(1 << 63), np.uint64((1 << 63) + 17), np.uint64((1 << 64) - 1)):
        for dt in (None, torch.uint64, torch.float64, torch.bool):
            with pytest.raises(TypeError):
                torch.full((2,), bad_val, dtype=dt, device=device)
        for out_dt, sentinel in ((torch.uint64, 7), (torch.float64, 7.0), (torch.bool, True)):
            out = torch.full((2,), sentinel, dtype=out_dt, device=device)
            with pytest.raises(TypeError):
                torch.full((2,), bad_val, out=out)
            assert out.tolist() == [sentinel, sentinel]


def test_full_rejects_meta_scalar_tensor_without_mutating_out(runtime):
    _, torch, device = runtime
    meta_scalar = torch.ones((), device="meta")
    assert meta_scalar.is_meta

    with pytest.raises(RuntimeError, match="meta"):
        torch.full((2,), meta_scalar, dtype=torch.float32, device=device)

    out = torch.full((2,), 7, dtype=torch.uint64, device=device)
    with pytest.raises(RuntimeError, match="meta"):
        torch.full((2,), meta_scalar, out=out)
    assert out.tolist() == [7, 7]

    # Non-scalar or requires_grad meta tensors still raise TypeError first.
    with pytest.raises(TypeError):
        torch.full((2,), torch.ones((), device="meta", requires_grad=True), dtype=torch.float32, device=device)
    with pytest.raises(TypeError):
        torch.full((2,), torch.ones((1,), device="meta"), dtype=torch.float32, device=device)
