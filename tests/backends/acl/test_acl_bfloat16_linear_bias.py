"""Real ACL regression for BF16 Linear's accumulator/bias boundary.

Host structure checks and independent NativeCPU controls are separate evidence.
This file must execute on real ACL; it is not part of the Host-only candidate run.
"""
import numpy as np
import pytest
import jittor as jt
from _helpers import capability as _test_capability
from jittor._runtime.dispatch import select_kernel
from jittor._runtime.fallback import forbid_backend_fallbacks
from jittor.backends.acl.kernels.neural import linear_bias_accumulator_acl


@pytest.fixture(autouse=True)
def acl_bfloat16():
    if not _test_capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("real ACL with BF16 MatMul input and FP32 output required")
    before = jt.core.backend_fallback_count()
    with jt.flag_scope(use_acl=1, use_cuda=1, amp_reg=0), forbid_backend_fallbacks():
        yield
    assert jt.core.backend_fallback_count() == before


@pytest.mark.parametrize("shape", [(2,), (1, 2), (8, 2), (2, 4, 2)])
def test_bias_uses_fp32_accumulator_before_one_bfloat16_round(shape):
    x = jt.ones(shape, dtype="bfloat16")
    weight = jt.array(np.array([[1., 1 / 256]], dtype=np.float32)).bfloat16()
    bias = jt.array(np.array([-1.], dtype=np.float32)).bfloat16()
    assert select_kernel("linear_bias_accumulator", x, weight, bias) is linear_bias_accumulator_acl
    actual = jt.nn.linear(x, weight, bias)
    split = jt.nn.linear(x, weight) + bias
    actual.sync(); split.sync()
    assert str(actual.dtype) == "bfloat16" and actual.location() == "device"
    np.testing.assert_array_equal(actual.numpy(), np.full(shape[:-1] + (1,), 1 / 256))
    np.testing.assert_array_equal(split.numpy(), np.zeros(shape[:-1] + (1,)))


def test_residual_is_not_folded_into_linear_accumulator():
    x = jt.array([[1.0078125]]).bfloat16()
    weight = jt.array([[1.0078125]]).bfloat16()
    bias = jt.array([1 / 256]).bfloat16()
    output = jt.nn.linear(x, weight, bias)
    residual_output = output + jt.array([[-1.]]).bfloat16()
    residual_output.sync()
    np.testing.assert_array_equal(output.numpy(), [[1.0234375]])
    np.testing.assert_array_equal(residual_output.numpy(), [[0.0234375]])


def test_first_gradients_keep_native_bfloat16_rounding():
    x = jt.ones((8, 2), dtype="bfloat16").start_grad()
    weight = jt.array([[1., 1 / 256]]).bfloat16().start_grad()
    bias = jt.array([-1.]).bfloat16().start_grad()
    output = jt.nn.linear(x, weight, bias)
    dx, dw, db = jt.grad(output.float32().sum(), [x, weight, bias])
    jt.sync([dx, dw, db])
    for value in (dx, dw, db):
        assert str(value.dtype) == "bfloat16" and value.location() == "device"
    np.testing.assert_array_equal(dx.numpy(), np.tile([[1., 1 / 256]], (8, 1)))
    np.testing.assert_array_equal(dw.numpy(), [[8., 8.]])
    np.testing.assert_array_equal(db.numpy(), [8.])


@pytest.mark.parametrize("rows,in_features,out_features", [(0, 2, 1), (2, 0, 1), (2, 2, 0)])
def test_empty_products_keep_shape_and_input_gradient_contract(rows, in_features, out_features):
    x = jt.ones((rows, in_features), dtype="bfloat16").start_grad()
    weight = jt.ones((out_features, in_features), dtype="bfloat16").start_grad()
    bias = jt.ones((out_features,), dtype="bfloat16").start_grad()
    output = jt.nn.linear(x, weight, bias)
    dx, dw, db = jt.grad(output.float32().sum(), [x, weight, bias])
    jt.sync([output, dx, dw, db])
    assert tuple(output.shape) == (rows, out_features)
    assert tuple(dx.shape) == (rows, in_features) and tuple(dw.shape) == (out_features, in_features)
    assert tuple(db.shape) == (out_features,)
    if rows and out_features:
        np.testing.assert_array_equal(output.numpy(), np.ones((rows, out_features)))
