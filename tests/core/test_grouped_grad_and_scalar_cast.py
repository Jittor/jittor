# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Regression tests for grouped-op None gradients and pending scalar casts."""

import unittest

import numpy as np

import jittor as jt
from _helpers import capability as _test_capability
from _helpers.runtime_policy import preserve_policy as _test_preserve_policy


class _NullFirstGradFn(jt.Function):
    """Custom Function whose grad returns None for the first input."""

    def execute(self, x, y):
        return y * 2.0

    def grad(self, grad_out):
        return None, grad_out * 2.0


class _StrictNonNullGradFn(jt.Function):
    """Custom Function whose grad assumes a non-None output gradient."""

    calls = 0

    def execute(self, x):
        return x * 4.0

    def grad(self, grad_out):
        _StrictNonNullGradFn.calls += 1
        return grad_out.cast("float32") * 4.0


@_test_preserve_policy(jt, "use_cuda")
class TestGroupedGradAndScalarCast(unittest.TestCase):
    use_cuda = 0

    def setUp(self):
        jt.flags.use_cuda = self.use_cuda

    def test_grouped_op_none_grad_preserves_other_consumer_grad(self):
        """A jt.Function returning None for an input must not erase gradients
        already accumulated on that input from another consumer."""
        x = jt.array(np.array([1.0, -2.0, 3.0, 4.0], dtype="float32"))
        y = jt.array(np.array([0.5, 1.5, -1.0, 2.0], dtype="float32"))
        # Place both orderings around the direct consumer so topological visit
        # order cannot mask overwriting an already-accumulated gradient.
        a = x * 3.0
        b = _NullFirstGradFn()(x, y)
        loss = (a + b).sum()
        gx, gy = jt.grad(loss, [x, y])
        np.testing.assert_allclose(gx.numpy(), np.full(4, 3.0, dtype="float32"), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(gy.numpy(), np.full(4, 2.0, dtype="float32"), rtol=1e-6, atol=1e-6)

        # Reverse creation order as well.
        x2 = jt.array(np.array([1.0, -2.0, 3.0, 4.0], dtype="float32"))
        y2 = jt.array(np.array([0.5, 1.5, -1.0, 2.0], dtype="float32"))
        b2 = _NullFirstGradFn()(x2, y2)
        a2 = x2 * 5.0
        loss2 = (b2 + a2).sum()
        gx2, gy2 = jt.grad(loss2, [x2, y2])
        np.testing.assert_allclose(gx2.numpy(), np.full(4, 5.0, dtype="float32"), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(gy2.numpy(), np.full(4, 2.0, dtype="float32"), rtol=1e-6, atol=1e-6)

    def test_grouped_op_skipped_when_all_output_grads_are_none(self):
        """A grouped op (jt.Function) whose outputs all receive None gradient
        must not have its grad() invoked with all-None arguments."""
        _StrictNonNullGradFn.calls = 0
        x = jt.array(np.array([1.0, 2.0, 3.0, 4.0], dtype="float32"))
        y = jt.array(np.array([0.5, -1.0, 1.5, 2.0], dtype="float32"))
        u = _StrictNonNullGradFn()(x)
        loss = _NullFirstGradFn()(u, y).sum()
        gx, gy = jt.grad(loss, [x, y])
        self.assertEqual(_StrictNonNullGradFn.calls, 0)
        np.testing.assert_allclose(gx.numpy(), np.zeros(4, dtype="float32"), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(gy.numpy(), np.full(4, 2.0, dtype="float32"), rtol=1e-6, atol=1e-6)

        # When another consumer feeds a real gradient to u, grad() runs once.
        _StrictNonNullGradFn.calls = 0
        u2 = _StrictNonNullGradFn()(x)
        loss2 = (_NullFirstGradFn()(u2, y) + u2 * 3.0).sum()
        gx2, gy2 = jt.grad(loss2, [x, y])
        self.assertEqual(_StrictNonNullGradFn.calls, 1)
        np.testing.assert_allclose(gx2.numpy(), np.full(4, 12.0, dtype="float32"), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(gy2.numpy(), np.full(4, 2.0, dtype="float32"), rtol=1e-6, atol=1e-6)

    def test_pending_host_scalar_applies_truncating_casts(self):
        """_pending_host_scalar must apply pending casts in order rather than
        peeling them and returning the pre-cast float."""
        s = jt.array(1.75, dtype="float32").cast("int32").cast("float32")
        val = jt.core._pending_host_scalar(s)
        self.assertIsNotNone(val)
        self.assertEqual(float(val), 1.0)

        s_neg = jt.array(-2.9, dtype="float32").cast("int32").cast("float32")
        val_neg = jt.core._pending_host_scalar(s_neg)
        self.assertIsNotNone(val_neg)
        self.assertEqual(float(val_neg), -2.0)

        s_bool = jt.array(2.5, dtype="float32").cast("bool").cast("float32")
        val_bool = jt.core._pending_host_scalar(s_bool)
        self.assertIsNotNone(val_bool)
        self.assertEqual(float(val_bool), 1.0)


@unittest.skipIf(
    not _test_capability.check_accelerator("cuda", backend=jt).enabled,
    "no usable CUDA in this build",
)
class TestGroupedGradAndScalarCastCUDA(TestGroupedGradAndScalarCast):
    use_cuda = 1


if __name__ == "__main__":
    unittest.main()
