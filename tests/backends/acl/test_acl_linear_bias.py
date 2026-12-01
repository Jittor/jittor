"""Ascend biased linear uses the caller's precision policy."""

import numpy as np
import pytest
import jittor as jt

from _helpers import capability


@pytest.mark.parametrize("reduced", [False, True])
def test_linear_bias_precision_and_output(reduced):
    if not capability.check_accelerator("acl", backend=jt).enabled:
        pytest.skip("ACL backend is unavailable")
    from jittor.backends.acl.kernels._soc import soc_name
    if not soc_name().startswith("Ascend910B"):
        pytest.skip("requires the 910B biased linear kernel")
    from jittor._runtime.dispatch import select_kernel
    from jittor.backends.acl.kernels.neural import linear_bias_acl

    rng = np.random.RandomState(19)
    x = rng.normal(size=(3, 5, 32)).astype(np.float32)
    w = rng.normal(size=(48, 32)).astype(np.float32)
    b = rng.normal(size=48).astype(np.float32)
    with jt.flag_scope(use_cuda=1, acl_allow_hf32=int(reduced)), jt.no_grad():
        a, weight, bias = map(jt.array, (x, w, b))
        assert select_kernel("linear_bias_accumulator", a, weight, bias) is linear_bias_acl
        actual = jt.nn.linear(a, weight, bias)
        actual.sync()
        assert actual.location() == "device"
        np.testing.assert_allclose(actual.numpy(), x @ w.T + b, rtol=2e-3 if reduced else 1e-5,
                                   atol=1e-2 if reduced else 1e-5)

    cotangent = rng.normal(size=(3, 5, 48)).astype(np.float32)
    with jt.flag_scope(use_cuda=1, acl_allow_hf32=int(reduced)), jt.enable_grad():
        a, weight, bias = map(jt.array, (x, w, b))
        assert select_kernel("linear_bias_accumulator", a, weight, bias) is linear_bias_acl
        actual = jt.nn.linear(a, weight, bias)
        grads = jt.grad((actual * jt.array(cotangent)).sum(), [a, weight, bias])
        expected = (cotangent @ w, cotangent.reshape(-1, 48).T @ x.reshape(-1, 32),
                    cotangent.sum(axis=(0, 1)))
        jt.sync(grads)
        for got, ref in zip(grads, expected):
            assert got.location() == "device"
            np.testing.assert_allclose(got.numpy(), ref, rtol=2e-3 if reduced else 1e-5,
                                       atol=1e-2 if reduced else 1e-5)
