# ***************************************************************
# Copyright (c) 2026 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Division backward reads its forward output ``z = x / y`` for ``dy = -dout * z / y``.

When ``z`` is materialized during forward (for example because slice views such
as ``unbind`` read it, or because forward syncs before backward runs) and no
Python reference retains ``z``, ``Node::release_pending_liveness`` frees ``z``'s
storage if ``VarFlags::_needed_by_backward`` is unset while leaving ``z`` marked
finished. Backward then launches a fused kernel reading the unbacked ``z`` and
fails ``check_input_is_backed`` in ``exec_runner.cc``.

This suite pins real and complex division output retention across CPU and CUDA,
along with the asymmetric stop-grad input cases and CUDA fp16 variance backward.
"""

import unittest

import numpy as np

import jittor as jt
from _helpers.common import JittorTestCase
from _helpers.device_types import instantiate_device_type_tests


def _normalized_quat_slice_loss(quats):
    denom = jt.sqrt((quats * quats).sum(dim=-1, keepdims=True)).maximum(1e-6)
    q = quats / denom
    w, x, y, z = (q[:, i:i + 1].reshape(-1) for i in range(4))
    out = w * x + y * z
    return (out * out).mean()


def _numerical_grad(fn, arr, eps=1e-4):
    grad = np.zeros_like(arr, dtype=np.float64)
    flat_in = arr.astype(np.float64).reshape(-1)
    flat_g = grad.reshape(-1)
    for i in range(flat_in.size):
        p = flat_in.copy()
        m = flat_in.copy()
        p[i] += eps
        m[i] -= eps
        flat_g[i] = (fn(p.reshape(arr.shape)) - fn(m.reshape(arr.shape))) / (2.0 * eps)
    return grad.astype(arr.dtype)


class TestDivideBackwardOutputRetention(JittorTestCase):
    def test_real_divide_materialized_views_retain_output_for_backward(self, device):
        rng = np.random.default_rng(0)
        quats_np = rng.standard_normal((8, 4)).astype(np.float32)

        def ref_loss(a):
            q = a / np.maximum(np.sqrt((a * a).sum(axis=-1, keepdims=True)), 1e-6)
            out = q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]
            return float((out * out).mean())

        expected = _numerical_grad(ref_loss, quats_np)

        quats = jt.array(quats_np)
        loss = _normalized_quat_slice_loss(quats)
        # Materialize forward before building backward (same order as torch loss.backward()).
        loss.sync()
        g = jt.grad(loss, quats)
        jt.sync_all()
        np.testing.assert_allclose(g.numpy(), expected, rtol=1e-3, atol=1e-4)

    def test_real_divide_stop_grad_numerator_retains_output_for_denominator_grad(self, device):
        x_np = np.array([[2.0, -3.0, 4.0, 5.0], [1.5, 2.5, -3.5, 0.5]], dtype=np.float32)
        y_np = np.array([[1.2, 0.8, 2.5, 1.5], [2.0, 1.5, 0.7, 3.0]], dtype=np.float32)

        def forward_loss(x, y):
            q = x / y
            parts = [q[:, i:i + 1].reshape(-1) for i in range(4)]
            return ((parts[0] + parts[1]) * (parts[2] - parts[3])).sum()

        x = jt.array(x_np).stop_grad()
        y = jt.array(y_np)
        loss = forward_loss(x, y)
        loss.sync()
        gy = jt.grad(loss, y)
        jt.sync_all()

        def ref_loss_y(yv):
            q = x_np.astype(np.float64) / yv
            return float(((q[:, 0] + q[:, 1]) * (q[:, 2] - q[:, 3])).sum())

        expected_y = _numerical_grad(ref_loss_y, y_np)
        np.testing.assert_allclose(gy.numpy(), expected_y, rtol=1e-3, atol=1e-4)

    def test_real_divide_stop_grad_denominator_still_differentiates_numerator(self, device):
        x_np = np.array([[2.0, -3.0, 4.0, 5.0], [1.5, 2.5, -3.5, 0.5]], dtype=np.float32)
        y_np = np.array([[1.2, 0.8, 2.5, 1.5], [2.0, 1.5, 0.7, 3.0]], dtype=np.float32)

        def forward_loss(x, y):
            q = x / y
            parts = [q[:, i:i + 1].reshape(-1) for i in range(4)]
            return (parts[0] * parts[1] + parts[2] * parts[3]).sum()

        x = jt.array(x_np)
        y = jt.array(y_np).stop_grad()
        loss = forward_loss(x, y)
        loss.sync()
        gx = jt.grad(loss, x)
        jt.sync_all()

        def ref_loss_x(xv):
            q = xv / y_np.astype(np.float64)
            return float((q[:, 0] * q[:, 1] + q[:, 2] * q[:, 3]).sum())

        expected_x = _numerical_grad(ref_loss_x, x_np)
        np.testing.assert_allclose(gx.numpy(), expected_x, rtol=1e-3, atol=1e-4)

    def test_complex_divide_materialized_views_retain_output_for_backward(self, device):
        x_np = np.array([[1.0 + 2.0j, -0.5 + 1.5j], [2.0 - 1.0j, 0.7 + 0.3j]], dtype=np.complex64)
        y_np = np.array([[1.5 - 0.5j, 2.0 + 1.0j], [-1.0 + 1.2j, 0.8 - 1.4j]], dtype=np.complex64)

        def forward_loss(x, y):
            q = x / y
            c0, c1 = q[:, 0:1].reshape(-1), q[:, 1:2].reshape(-1)
            prod = c0 * c1
            # Real scalar loss: sum(|c0 * c1|^2)
            return (prod * prod.conj()).real.sum()

        x = jt.array(x_np)
        y = jt.array(y_np)
        loss = forward_loss(x, y)
        loss.sync()
        gx, gy = jt.grad(loss, [x, y])
        jt.sync_all()

        # Wirtinger gradient for L = sum(|q0 * q1|^2), q = x / y:
        # dL/dq_conj = (prod) * conj(other_q) -> PyTorch/Jittor grad = 2 * dL/dz_conj
        q_ref = x_np.astype(np.complex128) / y_np.astype(np.complex128)
        prod_ref = q_ref[:, 0] * q_ref[:, 1]
        # d(|p|^2)/dp* = p => grad_p = 2 * p (matching Jittor/PyTorch convention for real loss)
        gp = 2.0 * prod_ref
        gq = np.stack([gp * np.conj(q_ref[:, 1]), gp * np.conj(q_ref[:, 0])], axis=-1)
        expected_gx = (gq / np.conj(y_np.astype(np.complex128))).astype(np.complex64)
        expected_gy = (-gq * np.conj(q_ref) / np.conj(y_np.astype(np.complex128))).astype(np.complex64)

        np.testing.assert_allclose(gx.numpy(), expected_gx, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(gy.numpy(), expected_gy, rtol=1e-4, atol=1e-4)

    def test_real_divide_second_derivative_after_syncing_first_grad(self, device):
        x_np = np.array([[2.0, -3.0, 4.0, 5.0], [1.5, 2.5, -3.5, 0.5]], dtype=np.float32)
        y_np = np.array([[1.2, 0.8, 2.5, 1.5], [2.0, 1.5, 0.7, 3.0]], dtype=np.float32)
        v_np = np.array([[0.3, -0.7, 1.1, -0.4], [0.9, 0.2, -0.5, 0.8]], dtype=np.float32)

        x = jt.array(x_np)
        y = jt.array(y_np)
        v = jt.array(v_np).stop_grad()

        def forward_loss(xv, yv):
            q = xv / yv
            parts = [q[:, i:i + 1].reshape(-1) for i in range(4)]
            return ((parts[0] + parts[1]) * (parts[2] - parts[3])).sum()

        loss = forward_loss(x, y)
        loss.sync()
        gy = jt.grad(loss, y)
        gy.sync()
        # Differentiate through the materialized first gradient of division.
        hvp_y = jt.grad((gy * v).sum(), y)
        jt.sync_all()

        def ref_gy(yv):
            # Analytical d/dy [sum((q0+q1)*(q2-q3))] with q = x / y:
            # dq = [q2-q3, q2-q3, q0+q1, -(q0+q1)], dy = -dq * q / y
            x64 = x_np.astype(np.float64)
            q = x64 / yv
            dq = np.stack([q[:, 2] - q[:, 3], q[:, 2] - q[:, 3], q[:, 0] + q[:, 1], -(q[:, 0] + q[:, 1])], axis=-1)
            return -dq * q / yv

        def ref_hvp_loss(yv):
            return float((ref_gy(yv) * v_np.astype(np.float64)).sum())

        expected_hvp = _numerical_grad(ref_hvp_loss, y_np)
        np.testing.assert_allclose(hvp_y.numpy(), expected_hvp, rtol=2e-3, atol=2e-3)

    def test_cuda_fp16_fast_reduce_var_unheld_output_backward(self, device):
        if device != "cuda":
            return
        rng = np.random.default_rng(1)
        x_np = rng.standard_normal((8, 16)).astype(np.float16)

        def forward_loss(x):
            v = jt.ops.fast_reduce_ext(x, 0, 1.0, False)
            p0, p1 = v[:4], v[4:]
            return (p0.float32() * 2.0 + p1.float32()).sum()

        x = jt.array(x_np)
        loss = forward_loss(x)
        loss.sync()
        gx = jt.grad(loss, x)
        jt.sync_all()
        actual = gx.numpy()
        self.assertEqual(tuple(actual.shape), x_np.shape)
        self.assertTrue(np.all(np.isfinite(actual)))

        # Analytical gradient for unbiased variance (correction=1.0, N=16) weighted by 2.0 on rows 0..3 and 1.0 on rows 4..7.
        x64 = x_np.astype(np.float64)
        row_weights = np.array([2.0] * 4 + [1.0] * 4, dtype=np.float64)[:, None]
        mean = x64.mean(axis=-1, keepdims=True)
        expected = (row_weights * 2.0 * (x64 - mean) / (x64.shape[-1] - 1.0)).astype(np.float16)
        self.assertGreater(float(np.max(np.abs(actual))), 0.05)
        np.testing.assert_allclose(actual.astype(np.float32), expected.astype(np.float32), rtol=5e-3, atol=5e-3)


instantiate_device_type_tests(TestDivideBackwardOutputRetention, globals())


if __name__ == "__main__":
    unittest.main()
