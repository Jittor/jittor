"""CPU serving RMSNorm keeps layout, cast, gradient and reader contracts."""
import numpy as np
import pytest
import torch
import jittor as jt

from jittor._runtime.fallback import forbid_backend_fallbacks


def _array(value):
    return value.detach().double().cpu().numpy().copy()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("round_before_weight", [False, True])
def test_cpu_rms_layout_and_mixed_weight_cast_order(dtype, round_before_weight):
    rng = np.random.default_rng(31)
    source = rng.normal(size=(2, 7, 3, 64))
    weights = rng.uniform(.5, 1.5, size=64)
    weight_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    with torch.no_grad(), forbid_backend_fallbacks():
        packed = torch.tensor(source, device="cpu", dtype=dtype)
        weight = torch.tensor(weights, device="cpu", dtype=weight_dtype)
        packed_before = _array(packed)
        transposed = packed.transpose(1, 2)
        actual = jt.nn.rms_norm(transposed, weight, round_before_weight=round_before_weight)
        expected = jt.nn.rms_norm(packed, weight, round_before_weight=round_before_weight).transpose(1, 2)
        assert actual.dtype == (weight_dtype if round_before_weight else dtype)
        assert actual.device.type == "cpu"
        assert not actual.requires_grad
        np.testing.assert_array_equal(_array(actual), _array(expected))
        # RMSNorm must not overwrite either operand or break the input view.
        np.testing.assert_array_equal(_array(packed), packed_before)
        np.testing.assert_array_equal(_array(transposed), packed_before.transpose(0, 2, 1, 3))
        np.testing.assert_array_equal(_array(weight), weights.astype("float64" if dtype == torch.float64 else "float32"))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("round_before_weight", [False, True])
def test_cpu_rms_transposed_input_and_weight_derivatives(dtype, round_before_weight):
    rng = np.random.default_rng(18332)
    np_dtype = "float64" if dtype == torch.float64 else "float32"
    source = rng.normal(size=(2, 3, 4, 64)).astype(np_dtype)
    weights = rng.uniform(.5, 1.5, size=64).astype(np_dtype)
    upstream = rng.normal(size=(2, 4, 3, 64)).astype(np_dtype)
    with forbid_backend_fallbacks():
        base = torch.tensor(source, device="cpu", dtype=dtype, requires_grad=True)
        weight = torch.tensor(weights, device="cpu", dtype=dtype, requires_grad=True)
        actual = jt.nn.rms_norm(base.transpose(1, 2), weight, round_before_weight=round_before_weight)
        assert actual.requires_grad and actual.dtype == dtype
        dx, dw = torch.autograd.grad((actual * torch.tensor(upstream, device="cpu", dtype=dtype)).sum(), (base, weight))
        x = source.transpose(0, 2, 1, 3).astype("float64")
        inv = 1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)
        g = upstream.astype("float64") * weights
        expected_dx = (g * inv - x * inv ** 3 * np.mean(g * x, axis=-1, keepdims=True)).transpose(0, 2, 1, 3)
        expected_dw = (upstream * x * inv).sum(axis=(0, 1, 2))
        # FP32 uses the existing functional RMS analytic-derivative budget
        # (test_functional_rms_norm.py). FP64 allows rounding from 64-term
        # row sums and 24-row weight sums against the FP64 closed form.
        tolerance = {"rtol": 1e-12, "atol": 1e-12} if dtype == torch.float64 else {"rtol": 2e-5, "atol": 2e-6}
        np.testing.assert_allclose(_array(actual), x * inv * weights, **tolerance)
        np.testing.assert_allclose(_array(dx), expected_dx, **tolerance)
        np.testing.assert_allclose(_array(dw), expected_dw, **tolerance)
        assert dx.dtype == dtype and dw.dtype == dtype


@pytest.mark.parametrize("materialized", [False, True])
@pytest.mark.parametrize("round_before_weight", [False, True])
def test_cpu_rms_old_reader_survives_input_and_weight_alias_writes(materialized, round_before_weight):
    source = np.arange(1, 49, dtype="float64").reshape(2, 3, 8) / 16
    weights = np.linspace(.5, 1.5, 8, dtype="float64")
    with torch.no_grad(), forbid_backend_fallbacks():
        base = torch.tensor(source, device="cpu", dtype=torch.float64)
        value = base.transpose(0, 1)
        weight = torch.tensor(weights, device="cpu", dtype=torch.float64)
        pointers = (base.data_ptr(), value.data_ptr(), weight.data_ptr())
        assert pointers[0] == pointers[1]
        old = jt.nn.rms_norm(value, weight, round_before_weight=round_before_weight)
        assert (base.data_ptr(), value.data_ptr(), weight.data_ptr()) == pointers
        x = source.transpose(1, 0, 2)
        expected_old = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6) * weights
        if materialized:
            np.testing.assert_allclose(_array(old), expected_old, rtol=1e-12, atol=1e-12)
        base.detach().add_(1.)
        weight.detach().mul_(2.)
        current = jt.nn.rms_norm(value, weight, round_before_weight=round_before_weight)
        changed = x + 1.
        expected_current = changed / np.sqrt(np.mean(changed * changed, axis=-1, keepdims=True) + 1e-6) * (weights * 2.)
        np.testing.assert_allclose(_array(old), expected_old, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(_array(current), expected_current, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(_array(value), changed)
        np.testing.assert_array_equal(_array(base), source + 1.)
        np.testing.assert_array_equal(_array(weight), weights * 2.)
        assert (base.data_ptr(), value.data_ptr(), weight.data_ptr()) == pointers
