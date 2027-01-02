"""Regression tests for torch.gradient dtype, spacing, scalar, and error contracts."""

import jittor as jt
import numpy as np
import pytest
import torch
from _helpers.common import device_flags_for, get_all_device_types


@pytest.fixture(params=get_all_device_types())
def device(request):
    with jt.flag_scope(**device_flags_for(request.param), backend_fallback="error"):
        yield request.param


def _assert_allclose(got, expected, device, atol=1e-5, rtol=1e-5):
    assert got.device.type == device
    np.testing.assert_allclose(got.detach().cpu().numpy(), expected, atol=atol, rtol=rtol)


def test_gradient_bool_and_uint8_dtype_contracts(device):
    b1 = torch.tensor([True, False, True], device=device)
    with pytest.raises(RuntimeError, match="Subtraction, the `-` operator, with two bool tensors is not supported"):
        torch.gradient(b1)
    assert torch.gradient(torch.tensor(True, device=device)) == ()
    assert torch.gradient(b1, dim=()) == ()

    u1 = torch.tensor([1, 2, 4], dtype=torch.uint8, device=device)
    with pytest.raises(RuntimeError, match=r"torch\.gradient does not support uint8 input\."):
        torch.gradient(u1)
    with pytest.raises(RuntimeError, match=r"torch\.gradient does not support uint8 input\."):
        torch.gradient(torch.tensor(1, dtype=torch.uint8, device=device))
    with pytest.raises(RuntimeError, match=r"torch\.gradient does not support uint8 input\."):
        torch.gradient(u1, dim=())


@pytest.mark.parametrize(
    "dtype,label",
    [(torch.uint16, "UInt16"), (torch.uint32, "UInt32"), (torch.uint64, "UInt64")],
)
def test_gradient_wide_unsigned_dtypes_do_not_wrap(device, dtype, label):
    u = torch.tensor([4, 2, 1], dtype=dtype, device=device)
    with pytest.raises(NotImplementedError, match=rf"not implemented for '{label}'"):
        torch.gradient(u)
    assert torch.gradient(torch.tensor(4, dtype=dtype, device=device)) == ()
    assert torch.gradient(u, dim=()) == ()
    with pytest.raises(IndexError, match="Dimension out of range"):
        torch.gradient(u, dim=5)


def test_gradient_complex_scalar_spacing(device):
    x_f32 = torch.tensor([1.0, 2.0, 4.0, 7.0], dtype=torch.float32, device=device)
    x_f64 = torch.tensor([1.0, 2.0, 4.0, 7.0], dtype=torch.float64, device=device)
    x_c64 = torch.tensor([1 + 1j, 2 + 2j, 4 + 4j, 7 + 7j], dtype=torch.complex64, device=device)
    x_2d = torch.tensor([[1.0, 2.0, 4.0], [2.0, 5.0, 9.0]], dtype=torch.float32, device=device)

    expected_f32_e1 = np.array([1.0, 1.5, 2.5, 3.0], dtype=np.complex64) / np.complex64(1 + 2j)
    expected_f32_e2 = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.complex64) / np.complex64(1 + 2j)
    expected_c64_e1 = np.array([1 + 1j, 1.5 + 1.5j, 2.5 + 2.5j, 3 + 3j], dtype=np.complex64) / np.complex64(1 + 2j)

    for sp in (1 + 2j, [1 + 2j], np.complex64(1 + 2j), [np.complex128(1 + 2j)]):
        (g,) = torch.gradient(x_f32, spacing=sp)
        assert g.dtype == torch.complex64
        _assert_allclose(g, expected_f32_e1, device)

    (g_e2,) = torch.gradient(x_f32, spacing=1 + 2j, edge_order=2)
    assert g_e2.dtype == torch.complex64
    _assert_allclose(g_e2, expected_f32_e2, device)

    (g_f64,) = torch.gradient(x_f64, spacing=1 + 2j)
    assert g_f64.dtype == torch.complex128
    _assert_allclose(g_f64, np.array([1.0, 1.5, 2.5, 3.0], dtype=np.complex128) / (1 + 2j), device)

    (g_c64,) = torch.gradient(x_c64, spacing=1 + 2j)
    assert g_c64.dtype == torch.complex64
    _assert_allclose(g_c64, expected_c64_e1, device)

    g0, g1 = torch.gradient(x_2d, spacing=[1 + 2j, 2.0])
    assert g0.dtype == torch.complex64
    assert g1.dtype == torch.float32
    _assert_allclose(g0, np.array([[1.0, 3.0, 5.0], [1.0, 3.0, 5.0]], dtype=np.complex64) / np.complex64(1 + 2j), device)
    _assert_allclose(g1, np.array([[0.5, 0.75, 1.0], [1.5, 1.75, 2.0]], dtype=np.float32), device)

    assert torch.gradient(torch.tensor(1.0, device=device), spacing=1 + 2j) == ()
    assert torch.gradient(x_f32, dim=(), spacing=1 + 2j) == ()


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_gradient_signed_int_promotes_to_default_dtype(device, dtype):
    x = torch.tensor([1, 2, 4], dtype=dtype, device=device)
    (g,) = torch.gradient(x)
    assert g.dtype == torch.float32
    _assert_allclose(g, [1.0, 1.5, 2.0], device)


def test_gradient_signed_int_respects_default_float64(device):
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        (g,) = torch.gradient(torch.tensor([1, 2, 4], device=device))
        assert g.dtype == torch.float64
        _assert_allclose(g, [1.0, 1.5, 2.0], device)
    finally:
        torch.set_default_dtype(old)


def test_gradient_numpy_scalars_and_bool_spacing(device):
    x1 = torch.tensor([1.0, 2.0, 4.0, 7.0], device=device)

    (g_dim64,) = torch.gradient(x1, dim=np.int64(0))
    _assert_allclose(g_dim64, [1.0, 1.5, 2.5, 3.0], device)

    (g_dim32,) = torch.gradient(x1, dim=np.int32(0))
    _assert_allclose(g_dim32, [1.0, 1.5, 2.5, 3.0], device)

    (g_dimlist,) = torch.gradient(x1, dim=[np.int64(0)])
    _assert_allclose(g_dimlist, [1.0, 1.5, 2.5, 3.0], device)

    (g_edge2,) = torch.gradient(x1, edge_order=np.int64(2))
    _assert_allclose(g_edge2, [0.5, 1.5, 2.5, 3.5], device)

    for sp in (np.int32(2), np.float32(2.0), [np.int32(2)], [np.float32(2.0)]):
        (g_sp,) = torch.gradient(x1, spacing=sp)
        _assert_allclose(g_sp, [0.5, 0.75, 1.25, 1.5], device)

    for sp in (True, [True], np.bool_(True)):
        (g_bool,) = torch.gradient(x1, spacing=sp)
        _assert_allclose(g_bool, [1.0, 1.5, 2.5, 3.0], device)


def test_gradient_spacing_homogeneous_list_and_error_messages(device):
    x1 = torch.tensor([1.0, 2.0, 4.0, 7.0], device=device)
    x2 = torch.tensor([[1.0, 2.0, 4.0], [2.0, 5.0, 9.0]], device=device)

    with pytest.raises(TypeError, match="expected Tensor as element 1 in argument 1, but got float"):
        torch.gradient(x2, spacing=[torch.tensor([1.0, 2.0], device=device), 1.5])
    with pytest.raises(TypeError, match="expected Tensor as element 0 in argument 1, but got float"):
        torch.gradient(x2, spacing=[1.5, torch.tensor([1.0, 2.0, 3.0], device=device)])
    with pytest.raises(TypeError, match="expected Tensor as element 1 in argument 1, but got float"):
        torch.gradient(x2, spacing=(torch.tensor([1.0, 2.0], device=device), 1.5))
    with pytest.raises(TypeError, match="expected Tensor as element 0 in argument 1, but got str"):
        torch.gradient(x1, spacing=["x"])

    with pytest.raises(TypeError, match=r"invalid combination of arguments - got \(Tensor, dim=bool\)"):
        torch.gradient(x1, dim=True)
    with pytest.raises(TypeError, match=r"invalid combination of arguments - got \(Tensor, edge_order=bool\)"):
        torch.gradient(x1, edge_order=True)
    with pytest.raises(
        TypeError, match=r"invalid combination of arguments - got \(Tensor, edge_order=numpy\.float64\)"
    ):
        torch.gradient(x1, edge_order=np.float64(1))
    with pytest.raises(
        TypeError, match=r"invalid combination of arguments - got \(Tensor, spacing=Tensor, dim=int\)"
    ):
        torch.gradient(x2, dim=1, spacing=torch.tensor([1.0, 2.0], device=device))
    with pytest.raises(TypeError, match=r"invalid combination of arguments - got \(Tensor, spacing=str\)"):
        torch.gradient(x1, spacing="x")

    with pytest.raises(
        RuntimeError,
        match=r"torch\.gradient expected each element of spacing to have one dimension, but got an element with 2 dimensions!",
    ):
        torch.gradient(x2, dim=1, spacing=[torch.tensor([[1.0, 2.0], [1.0, 2.0]], device=device)])
    with pytest.raises(
        RuntimeError,
        match=r"torch\.gradient expected each element of spacing to have one dimension, but got an element with 0 dimensions!",
    ):
        torch.gradient(x2, dim=1, spacing=[torch.tensor(1.0, device=device)])
    with pytest.raises(
        RuntimeError,
        match=r"torch\.gradient expected spacing to be unspecified, a scalar, or a list of length equal to 'self\.dim\(\) = 2', since dim argument was not given, but got a list of length 3",
    ):
        torch.gradient(x2, spacing=[1.0, 2.0, 3.0])
    with pytest.raises(
        RuntimeError,
        match=r"torch\.gradient expected spacing to be unspecified, a scalar or it's spacing and dim arguments to have the same length, but got a spacing argument of length 1 and a dim argument of length 2\.",
    ):
        torch.gradient(x2, dim=(0, 1), spacing=(1.0,))
