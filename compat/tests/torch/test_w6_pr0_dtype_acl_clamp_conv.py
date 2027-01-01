"""Wave 6 PR 0 regressions for scalar dtypes, ACL clamp dispatch, and conv2d backward."""

import pytest
import torch
import jittor as jt
import torch.nn.functional as F

from _helpers.capability import require_accelerator
from backends.acl.kernels import tensor as acl_tensor


_SCALAR_DTYPES = ((bool, torch.bool), (int, torch.int64),
                  (float, torch.float64), (complex, torch.complex128))


@pytest.mark.parametrize("factory", [
    lambda dtype: torch.tensor([0], dtype=dtype),
    lambda dtype: torch.as_tensor([0], dtype=dtype),
    lambda dtype: torch.zeros((1,), dtype=dtype),
    lambda dtype: torch.ones((1,), dtype=dtype),
    lambda dtype: torch.empty((1,), dtype=dtype),
    lambda dtype: torch.full((1,), 0, dtype=dtype),
    lambda dtype: torch.eye(1, dtype=dtype),
    lambda dtype: torch.zeros_like(torch.ones((1,)), dtype=dtype),
    lambda dtype: torch.ones_like(torch.ones((1,)), dtype=dtype),
    lambda dtype: torch.empty_like(torch.ones((1,)), dtype=dtype),
    lambda dtype: torch.full_like(torch.ones((1,)), 0, dtype=dtype),
], ids=["tensor", "as_tensor", "zeros", "ones", "empty", "full", "eye",
       "zeros_like", "ones_like", "empty_like", "full_like"])
def test_python_scalar_dtype_factory_contract(factory):
    for scalar_type, expected in _SCALAR_DTYPES:
        result = factory(scalar_type)
        assert result.dtype is expected


@pytest.mark.parametrize("bad", [str, object, "float32"])
def test_factory_dtype_rejects_strings_and_other_types(bad):
    for factory in (
        lambda: torch.tensor([0], dtype=bad),
        lambda: torch.as_tensor([0], dtype=bad),
        lambda: torch.zeros((1,), dtype=bad),
        lambda: torch.eye(1, dtype=bad),
    ):
        with pytest.raises(TypeError):
            factory()


@pytest.mark.parametrize("name,args,expected", [
    ("arange", (3,), torch.int64),
    ("linspace", (0, 1, 3), torch.int64),
    ("logspace", (0, 1, 3), torch.int64),
])
def test_python_scalar_dtype_range_factories_and_out(name, args, expected):
    factory = getattr(torch, name)
    result = factory(*args, dtype=int)
    assert result.dtype is expected
    out = torch.empty(result.shape, dtype=expected)
    assert factory(*args, dtype=int, out=out) is out
    assert out.dtype is expected


@pytest.mark.parametrize("name,args", [
    ("arange", (3,)),
    ("linspace", (0, 1, 3)),
    ("logspace", (0, 1, 3)),
])
def test_python_scalar_dtype_range_rejections_match_torch(name, args):
    factory = getattr(torch, name)
    with pytest.raises(NotImplementedError):
        factory(*args, dtype=bool)


@pytest.mark.parametrize("bad", [str, object, "float32"])
def test_range_out_rejects_invalid_dtype(bad):
    out = torch.empty((3,), dtype=torch.int64)
    with pytest.raises(TypeError):
        torch.arange(3, dtype=bad, out=out)


def test_acl_clamp_supported_guard_and_cpu_fallback():
    x = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float32)
    assert acl_tensor.clamp_supported(x, -1.0, 1.0)
    assert not acl_tensor.clamp_supported(x, torch.tensor(-1.0), 1.0)
    assert not acl_tensor.clamp_supported(torch.empty((0,), dtype=torch.float32), -1.0, 1.0)
    assert not acl_tensor.clamp_supported(x, float("nan"), 1.0)
    assert not acl_tensor.clamp_supported(x, 1.0, -1.0)
    assert not acl_tensor.clamp_supported(torch.ones((1,), dtype=torch.float64), -1.0, 1.0)
    with jt.flag_scope(use_cuda=0):
        result = x.clamp(-1.0, 1.0)
    assert isinstance(result, jt.Var)
    assert result is not None
    assert result.tolist() == [-1.0, 0.0, 1.0]


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def conv_device(request):
    if request.param == "cuda":
        require_accelerator("cuda")
    return request.param


def test_conv2d_backward_with_frozen_weight(conv_device):
    x0 = torch.randn((1, 3, 7, 7), device=conv_device, dtype=torch.float32, requires_grad=True)
    y = torch.randn_like(x0)
    x = x0 * y
    weight = torch.ones((3, 1, 5, 5), device=conv_device, dtype=torch.float32).stop_grad()
    loss = F.conv2d(x, weight, padding=2, groups=3).square().mean()
    loss.backward()
    assert x0.grad is not None
    assert torch.isfinite(x0.grad).all()


def test_conv2d_backward_with_frozen_input(conv_device):
    x = torch.randn((1, 3, 7, 7), device=conv_device, dtype=torch.float32).stop_grad()
    w0 = torch.randn((3, 1, 5, 5), device=conv_device, dtype=torch.float32, requires_grad=True)
    weight = w0 * 1.0
    loss = F.conv2d(x, weight, padding=2, groups=3).square().mean()
    loss.backward()
    assert w0.grad is not None
    assert torch.isfinite(w0.grad).all()


def test_randint_like_bool_and_complex_dtype_contracts():
    source = torch.zeros((32,), dtype=torch.float32)
    result = torch.randint_like(source, 0, 2, dtype=bool)
    assert result.dtype is torch.bool
    with pytest.raises(RuntimeError, match="integral, floating-point and boolean"):
        torch.randint_like(source, 0, 2, dtype=complex)
    with pytest.raises(RuntimeError, match="integral, floating-point and boolean"):
        torch.randint_like(source, 0, 2, dtype=torch.complex64)
    with pytest.raises(RuntimeError, match="integral, floating-point and boolean"):
        torch.randint_like(source, 0, 2, dtype=torch.complex128)


def test_arange_descending_and_explicit_scalar_dtypes():
    with pytest.raises(RuntimeError, match="inconsistent"):
        torch.arange(5, 0)
    with pytest.raises(NotImplementedError):
        torch.arange(3, dtype=bool)
    with pytest.raises(NotImplementedError):
        torch.arange(3, dtype=complex)


def test_range_out_dtype_mismatch_is_rejected_after_scalar_normalization():
    out = torch.empty((3,), dtype=torch.int64)
    with pytest.raises(RuntimeError, match="dtype"):
        torch.arange(3, dtype=float, out=out)
    with pytest.raises(RuntimeError, match="dtype"):
        torch.linspace(0, 1, 3, dtype=complex, out=out)


def test_acl_clamp_supported_keyword_and_none_guards():
    x = torch.ones((2,), dtype=torch.float32)
    assert acl_tensor.clamp_supported(x, min_v=-1.0, max_v=1.0)
    assert acl_tensor.clamp_supported(x, None, None)
    assert not acl_tensor.clamp_supported(x, min_v=True, max_v=1.0)
    assert not acl_tensor.clamp_supported(x, min_v=0.0, max_v=False)
    assert not acl_tensor.clamp_supported(x, min_v=torch.tensor(0.0), max_v=None)
    assert not acl_tensor.clamp_supported(torch.ones((2,), dtype=torch.bool), 0.0, 1.0)


def test_conv2d_backward_bias_retain_graph_and_dynamic_freezing():
    x = torch.randn((1, 3, 7, 7), dtype=torch.float32, requires_grad=True)
    weight = torch.randn((3, 1, 5, 5), dtype=torch.float32, requires_grad=True)
    bias = torch.randn((3,), dtype=torch.float32, requires_grad=True)
    loss = F.conv2d(x, weight, bias=bias, padding=2, groups=3).square().mean()
    loss.backward(retain_graph=True)
    assert x.grad is not None and weight.grad is not None and bias.grad is not None
    x.stop_grad()
    weight.stop_grad()
    with jt.no_grad():
        frozen = F.conv2d(x, weight, bias=bias, padding=2, groups=3)
    assert isinstance(frozen, jt.Var)
    assert frozen.shape == (1, 3, 7, 7)
