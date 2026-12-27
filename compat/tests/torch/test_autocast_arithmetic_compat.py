"""Torch autocast operator policy, exercised on independent CPU/CUDA backends."""
import numpy as np
import pytest
import torch


from _device_assertions import require_residency


@pytest.fixture(params=['cpu', pytest.param('cuda', marks=pytest.mark.cuda)])
def device(request):
    if request.param == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA is unavailable')
    return request.param


@pytest.mark.parametrize('precision', ['float16', 'bfloat16'])
def test_autocast_fp32_arithmetic_and_rsqrt(device, precision):
    if device == 'cpu' and precision == 'float16':
        pytest.skip('harness-limited: these CPU autocast arithmetic checks are pinned to bfloat16')
    values = np.array([1.00123, 2.34567, 4.12345], dtype=np.float32)
    x = torch.tensor(values, dtype=torch.float32, device=device).requires_grad_(True)
    with torch.autocast(device_type=device, dtype=getattr(torch, precision)):
        outputs = (x + x, x * x, x.mul(x), torch.mul(x, x), x.pow(2), torch.pow(x, 2),
                   x.square(), torch.rsqrt(x), x.rsqrt())
        for output in outputs:
            assert output.dtype == torch.float32
            require_residency(output, device)
        loss = (x * x).sum()
    for output in outputs[:1]:
        np.testing.assert_allclose(output.detach().cpu().numpy(), values + values, rtol=1e-6, atol=1e-7)
    for output in outputs[1:7]:
        np.testing.assert_allclose(output.detach().cpu().numpy(), values * values, rtol=1e-6, atol=1e-7)
    for output in outputs[7:]:
        np.testing.assert_allclose(output.detach().cpu().numpy(), 1 / np.sqrt(values), rtol=1e-6, atol=1e-7)
    loss.backward()
    require_residency(x.grad, device)
    np.testing.assert_allclose(x.grad.detach().cpu().numpy(), values * 2, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize('precision', ['float16', 'bfloat16'])
def test_autocast_rsqrt_half_input_and_matmul_policy(device, precision):
    if device == 'cpu' and precision == 'float16':
        pytest.skip('harness-limited: these CPU autocast arithmetic checks are pinned to bfloat16')
    dtype = getattr(torch, precision)
    half = torch.tensor([1.25, 2.5], dtype=dtype, device=device)
    matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32, device=device)
    with torch.autocast(device_type=device, dtype=dtype):
        inverse = torch.rsqrt(half)
        product = torch.mm(matrix, matrix)
    assert inverse.dtype == (torch.float32 if device == 'cuda' else dtype)
    assert product.dtype == dtype
    require_residency(inverse, device)
    require_residency(product, device)


def test_disabled_nested_autocast_restores_fp32(device):
    x = torch.tensor([1.00123, 2.34567], dtype=torch.float32, device=device)
    outer = torch.float16 if device == 'cuda' else torch.bfloat16
    with torch.autocast(device_type=device, dtype=outer):
        with torch.autocast(device_type=device, enabled=False):
            result = x * x
            assert result.dtype == torch.float32
    np.testing.assert_allclose(result.detach().cpu().numpy(), np.array([1.00123, 2.34567], dtype=np.float32) ** 2,
                               rtol=1e-6, atol=1e-7)


def test_autocast_enter_exit_refreshes_once(device, monkeypatch):
    from jittor.compat.torch import amp as compat_amp

    calls = 0
    orig_refresh = compat_amp._refresh_amp_register

    def counting_refresh():
        nonlocal calls
        calls += 1
        return orig_refresh()

    monkeypatch.setattr(compat_amp, "_refresh_amp_register", counting_refresh)
    prev_enabled = torch.is_autocast_enabled(device)
    prev_dtype = torch.get_autocast_dtype(device)
    with torch.autocast(device, dtype=torch.bfloat16):
        assert calls == 1
        assert torch.is_autocast_enabled(device)
        assert torch.get_autocast_dtype(device) == torch.bfloat16
    assert calls == 2
    assert torch.is_autocast_enabled(device) == prev_enabled
    assert torch.get_autocast_dtype(device) == prev_dtype


@pytest.mark.parametrize('method', [False, True])
def test_autocast_sqrt_keeps_input_precision(device, method):
    values = np.array([.25, 2., 9.], dtype=np.float32)
    inputs = torch.tensor(values, device=device, requires_grad=True)
    with torch.autocast(device, dtype=torch.bfloat16):
        output = inputs.sqrt() if method else torch.sqrt(inputs)
        assert torch.sqrt(inputs.half()).dtype == torch.float16
    require_residency(output, device)
    assert output.dtype == torch.float32
    np.testing.assert_array_equal(output.detach().cpu().numpy(), np.sqrt(values))
    output.sum().backward()
    require_residency(inputs.grad, device)
    np.testing.assert_array_equal(inputs.grad.cpu().numpy(), .5 / np.sqrt(values))


@pytest.mark.parametrize('precision', ['float16', 'bfloat16'])
def test_autocast_preserves_double_contractions(device, precision):
    dtype = getattr(torch, precision)
    values = torch.tensor([[1.0000000001, 2.], [3., 4.]], dtype=torch.float64,
                          device=device, requires_grad=True)
    weight = torch.nn.Parameter(torch.eye(2, device=device, dtype=torch.float64))
    with torch.autocast(device, dtype=dtype):
        outputs = (torch.matmul(values, weight), values @ weight, torch.mm(values, weight))
        if hasattr(values, 'float_auto'):
            assert values.float_auto().dtype == torch.float64
        assert torch.matmul(values.float(), weight.float()).dtype == dtype
    for output in outputs:
        require_residency(output, device)
        assert output.dtype == torch.float64
        np.testing.assert_array_equal(output.detach().cpu().numpy(), values.detach().cpu().numpy())
    outputs[0].sum().backward()
    for gradient in (values.grad, weight.grad):
        require_residency(gradient, device)
        assert gradient.dtype == torch.float64
    np.testing.assert_array_equal(values.grad.cpu().numpy(), np.ones((2, 2)))
    np.testing.assert_array_equal(weight.grad.cpu().numpy(), [[4.0000000001] * 2, [6.] * 2])


@pytest.mark.parametrize('precision', ['float16', 'bfloat16'])
@pytest.mark.parametrize('other', ['float32', 'float16', 'bfloat16'])
def test_autocast_rejects_mixed_double_contractions(device, precision, other):
    double = torch.eye(2, dtype=torch.float64, device=device)
    reduced = torch.eye(2, dtype=getattr(torch, other), device=device)
    with torch.autocast(device, dtype=getattr(torch, precision)):
        for left, right in ((double, reduced), (reduced, double)):
            for product in (torch.mm, torch.matmul, torch.Tensor.__matmul__):
                with pytest.raises(RuntimeError, match="same dtype|scalar type"):
                    product(left, right)
