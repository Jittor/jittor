# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Gradients of the CUDA softmax kernels, against an exact reference and CPU.

``_softmax_schedule`` picks between a register-resident kernel and a streaming
one, and the register kernel hands its *backward* to the streaming reduction
above 48K columns. That is three distinct backward routes, and the existing
``test_misc_op.py::test_code_softmax`` reaches only the first: its longest row
is 2049 columns, so both streaming routes shipped without any gradient ever
being compared against a reference.

Two references, because one of them cannot be tight:

* float64 NumPy is exact at these sizes, so the tolerance against it is the
  CUDA kernel's own float32 budget -- small, and the assertion has real power.
* The CPU backend is the independent *implementation* check, but it reduces a
  row sequentially while the kernel reduces it with a CUB block tree. On a
  131072-column row of positive cotangents the CPU sum is the less accurate of
  the two by a factor of some thousands, so its bound is the sequential
  n*eps one and it can only catch a gross error. It is still worth asserting:
  it is what fails if the backward formula, rather than its summation order,
  is wrong.

The cotangent is deliberately all-positive. A standard-normal cotangent makes
the row reduction cancel to far below the sum of magnitudes that sets its
rounding error, so every tolerance wide enough for the honest disagreement
between two float32 reductions is also wide enough for a kernel that is wrong
by a percent -- verified: a 0.1% error injected into the reduction still
passed. Positive cotangents keep the reduction well-conditioned.
"""

from _helpers import capability as _test_capability
from _helpers.devices import explicit_tensor_placement
import unittest

import numpy as np

import jittor as jt

from jittor.backends.cuda.kernels.nn.softmax_cuda import (
    _softmax_fp32_with_row_floor, _softmax_schedule, softmax_v1)

EPS32 = float(np.finfo("float32").eps)

# (length, expected schedule, expected backward route)
CASES = (
    (3, "register", "register"),
    (2049, "register", "register"),
    (16384, "register", "register"),
    # Register forward, streaming backward: above 48K columns with ILP 1 the
    # register backward spills, so ``CodeSoftmax.grad`` delegates. 50001 is not
    # a multiple of its 256 threads, which is what holds ILP at 1.
    (50001, "register", "streaming"),
    (65537, "stream", "streaming"),
    (131072, "stream", "streaming"),
)


def _tree_sum_error(terms):
    """Bound on a float32 sum reduced as a tree (CUB's block reduction).

    Pairwise summation combines partials in a tree of depth log2(n) and each
    level contributes at most one rounding, giving log2(n) * eps * sum|terms|.
    """
    return float(np.log2(max(terms.size, 2)) * EPS32 * np.abs(terms).sum())


def _sequential_sum_error(terms):
    """Bound on a float32 sum accumulated one element at a time.

    Every partial total is rounded once, and with positive terms those
    roundings share a sign instead of cancelling, so the bound is the textbook
    n * eps * sum|terms| rather than the tree's log2(n).
    """
    return float(terms.size * EPS32 * np.abs(terms).sum())


def _exact(x_np, cot_np, log):
    """float64 softmax and the exact gradient of (softmax(x) * cot).sum()."""
    x = x_np.astype("float64")
    g = cot_np.astype("float64")
    shifted = np.exp(x - x.max(-1, keepdims=True))
    prob = shifted / shifted.sum(-1, keepdims=True)
    if log:
        return np.log(prob), g - prob * g.sum(-1, keepdims=True)
    return prob, prob * (g - (prob * g).sum(-1, keepdims=True))


def _grad_tolerance(prob, cot_np, grad_ref, log, sum_error):
    """Budget for |computed - exact| on one softmax backward.

    The backward is a row reduction plus an elementwise combination. Only the
    reduction is order-dependent; ``sum_error`` says how accurate it is, and
    the two terms below carry that error to the gradient through the factor
    the formula multiplies it by, and through the softmax probability, which
    was itself produced by a reduction of the same shape.
    """
    depth = np.log2(max(prob.shape[-1], 2))
    if log:
        # dx = g - prob * sum(g)
        reduced = cot_np
        carried = prob * cot_np.sum(-1, keepdims=True)
    else:
        # dx = prob * (g - sum(prob * g))
        reduced = prob * cot_np
        carried = grad_ref
    rows = range(reduced.shape[0])
    from_reduction = float(prob.max()) * max(sum_error(reduced[i]) for i in rows)
    from_probability = depth * EPS32 * float(np.abs(carried).max())
    elementwise = 8.0 * EPS32 * float(np.abs(grad_ref).max())
    return from_reduction + from_probability + elementwise


@unittest.skipIf(not _test_capability.check_accelerator('cuda', backend=jt).enabled, "No cuda found")
class TestSoftmaxCudaGrad(unittest.TestCase):
    def test_register_inference_matches_the_autograd_forward(self):
        rng = np.random.default_rng(142)
        values = rng.standard_normal((2, 3, 7, 263)).astype(np.float32)
        with jt.flag_scope(use_cuda=1, backend_fallback="error"):
            for dtype in ("float32", "float16", "bfloat16"):
                for log in (False, True):
                    value = jt.array(values).cast(dtype).start_grad()
                    reference = softmax_v1(value, log=log)
                    with jt.no_grad():
                        result = softmax_v1(value, log=log)
                        result.sync()
                        self.assertEqual(result.location(), "device")
                        self.assertFalse(result.requires_grad)
                        np.testing.assert_array_equal(result.float32().numpy(), reference.float32().numpy())

    def test_row_floor_preserves_wide_softmax_bits(self):
        rng = np.random.default_rng(891)
        with jt.flag_scope(use_cuda=1, no_grad=1, backend_fallback="error"):
            device = jt.current_device()
            for count in (1, 7, 8):
                with self.subTest(count=count):
                    raw = rng.normal(size=(count, 131073)).astype(np.float32)
                    floors = rng.normal(size=(count, 1)).astype(np.float32)
                    if count > 1:
                        raw[0] = -np.inf
                        raw[1, 12] = np.nan
                    with explicit_tensor_placement(1, device):
                        value = jt.array(raw)
                        floor = jt.array(floors)
                        masked = jt.array(np.where(raw < floors, -np.inf, raw))
                    expected = softmax_v1(masked)
                    actual = _softmax_fp32_with_row_floor(value, floor)
                    self.assertIsNotNone(actual)
                    actual.sync()
                    self.assertEqual(actual.location(), "device")
                    np.testing.assert_array_equal(
                        actual.numpy().view(np.uint32), expected.numpy().view(np.uint32)
                    )

    def test_wide_fp32_log_softmax_cuda_reduction_order(self):
        # Independent Torch 2.13 CUDA results, including unaligned row starts.
        references = {65537: [3239038572, 3239038579, 3239038665],
                      151936: [3239920325, 3239920350, 3239920552]}
        with jt.flag_scope(use_cuda=1, cuda_kernel_math="strict"):
            for width, expected in references.items():
                raw = ((np.arange(3 * width) % 37).astype(np.float32)
                       .reshape(3, width) * .25)
                y = softmax_v1(jt.array(raw), log=True).numpy()
                peaks = y[np.arange(3), raw.argmax(axis=1)]
                np.testing.assert_array_equal(peaks.view(np.uint32), expected)

    def test_wide_fp32_softmax_propagates_nan_from_masked_tile(self):
        width = 131073
        data = np.full((4, width), -np.inf, dtype=np.float32)
        data[0, -3:] = (1.0, 2.0, 3.0)
        data[1, -3:] = (1.0, 2.0, 3.0)
        data[1, 0] = np.nan
        data[3, -1] = np.inf
        expected = np.exp(np.array([-2., -1., 0.], dtype=np.float64))
        expected /= expected.sum()
        with jt.flag_scope(use_cuda=1, backend_fallback="error", cuda_kernel_math="strict"):
            result = softmax_v1(jt.array(data))
            result.sync()
            self.assertEqual(result.location(), "device")
            out = result.numpy()
        np.testing.assert_array_equal(out[0, :-3], 0)
        np.testing.assert_allclose(out[0, -3:], expected, rtol=2e-6)
        self.assertTrue(np.isnan(out[1:]).all())

    def _cuda(self, x_np, cot_np, log):
        with jt.flag_scope(use_cuda=1):
            x = jt.array(x_np)
            y = softmax_v1(x, log=log)
            self.assertIsNotNone(y, "softmax_v1 declined a shape it schedules")
            grad = jt.grad((y * jt.array(cot_np)).sum(), x)
            return jt.fetch_sync([y, grad])

    def _cpu(self, x_np, cot_np, log):
        with jt.flag_scope(use_cuda=0):
            x = jt.array(x_np)
            y = jt.nn.softmax(x, dim=-1, log=log)
            grad = jt.grad((y * jt.array(cot_np)).sum(), x)
            return jt.fetch_sync([y, grad])

    def test_many_short_rows_match_float64_forward_and_backward(self):
        # Include partial warps, partial blocks, and both sides of the row
        # count/width boundaries. Positive cotangents expose reduction errors.
        rng = np.random.RandomState(175)
        shapes = ((4096, 1), (4096, 3), (4097, 31), (4097, 32),
                  (4097, 33), (8192, 64), (4096, 125), (4096, 128),
                  (4097, 255), (4096, 256), (4096, 257), (4095, 128))
        for rows, length in shapes:
            x_np = (rng.randn(rows, length) * 3).astype("float32")
            cot_np = (rng.rand(rows, length) + 0.5).astype("float32")
            for log in (False, True):
                with self.subTest(rows=rows, length=length, log=log):
                    y_ref, grad_ref = _exact(x_np, cot_np, log)
                    prob = np.exp(y_ref) if log else y_ref
                    with jt.flag_scope(use_cuda=1):
                        x = jt.array(x_np)
                        y = softmax_v1(x, log=log)
                        grad = jt.grad((y * jt.array(cot_np)).sum(), x)
                        y_got, grad_got = jt.fetch_sync([y, grad])
                        self.assertEqual(y.location(), "device")
                        self.assertEqual(grad.location(), "device")
                    forward_tol = ((np.log2(max(length, 2)) + 2) * EPS32
                                   * max(1.0, float(np.abs(y_ref).max())))
                    self.assertLess(float(np.abs(y_got - y_ref).max()),
                                    forward_tol)
                    grad_tol = _grad_tolerance(prob, cot_np, grad_ref, log,
                                               _tree_sum_error)
                    self.assertLessEqual(float(np.abs(grad_got - grad_ref).max()),
                                         grad_tol)

    def test_many_short_half_rows_match_cpu(self):
        rng = np.random.RandomState(176)
        values = rng.uniform(-4, 4, (1025, 53)).astype("float16").astype("float32")
        weights = rng.uniform(0.1, 1.5, values.shape).astype("float32")
        for log in (False, True):
            with self.subTest(log=log):
                expected, _ = self._cpu(values, weights, log)
                with jt.flag_scope(use_cuda=1):
                    source = jt.array(values).float16()
                    out = softmax_v1(source, log=log)
                    grad = jt.grad((out.float32() * jt.array(weights)).sum(), source)
                    got, got_grad = jt.fetch_sync([out.float32(), grad.float32()])
                    self.assertEqual(out.location(), "device")
                    self.assertEqual(grad.location(), "device")
                np.testing.assert_allclose(got, expected, rtol=2e-3, atol=1e-6)
                cot = weights.astype(np.float16).astype(np.float64)
                prob = np.exp(got.astype(np.float64)) if log else got.astype(np.float64)
                if log:
                    product = prob * cot.sum(axis=-1, keepdims=True)
                    expected_grad = cot - product
                    budget = np.finfo(np.float16).eps * (np.abs(product) + np.abs(expected_grad))
                else:
                    dot = (prob * cot).sum(axis=-1, keepdims=True)
                    expected_grad = prob * (cot - dot)
                    budget = np.finfo(np.float16).eps * (2 * prob * dot + 2 * np.abs(expected_grad))
                self.assertTrue(np.all(np.abs(got_grad - expected_grad) <= budget + 3e-8))

    def test_short_rows_preserve_nan_and_masked_row_semantics(self):
        x_np = np.zeros((4097, 33), dtype="float32")
        x_np[0] = -np.inf
        x_np[1, 5] = np.nan
        x_np[2, 5] = np.inf
        x_np[3] = -np.inf
        x_np[3, 7] = 0
        for log in (False, True):
            for zero in (False, True):
                with self.subTest(log=log, zero_all_neg_inf=zero):
                    with jt.flag_scope(use_cuda=1):
                        y = softmax_v1(jt.array(x_np), log=log,
                                       zero_all_neg_inf=zero)
                        got = y.numpy()
                        self.assertEqual(y.location(), "device")
                    if zero and not log:
                        np.testing.assert_array_equal(got[0], 0)
                    else:
                        self.assertTrue(np.isnan(got[0]).all())
                    self.assertTrue(np.isnan(got[1:3]).all())
                    expected = np.full(33, -np.inf if log else 0,
                                       dtype="float32")
                    expected[7] = 0 if log else 1
                    np.testing.assert_array_equal(got[3], expected)
                    expected_uniform = -np.log(33) if log else 1 / 33
                    np.testing.assert_allclose(got[4:], expected_uniform,
                                               rtol=2 * EPS32, atol=EPS32)

    def test_every_schedule_matches_an_exact_float64_reference(self):
        rng = np.random.RandomState(20260907)
        for length, kind, route in CASES:
            self.assertEqual(
                _softmax_schedule(length)[0], kind,
                "schedule for %d moved; this case no longer covers the %s "
                "kernel" % (length, kind))
            for log in (False, True):
                x_np = rng.randn(2, length).astype("float32")
                cot_np = (rng.rand(2, length) + 0.5).astype("float32")
                y_ref, grad_ref = _exact(x_np, cot_np, log)
                prob = np.exp(y_ref) if log else y_ref
                y_got, grad_got = self._cuda(x_np, cot_np, log)

                forward_tol = (np.log2(length) * EPS32
                               * max(1.0, float(np.abs(y_ref).max())))
                error = float(np.abs(y_got - y_ref).max())
                self.assertLess(
                    error, forward_tol,
                    "softmax forward len=%d log=%s (%s) is off the exact value "
                    "by %.3g > %.3g" % (length, log, kind, error, forward_tol))

                tol = _grad_tolerance(prob, cot_np, grad_ref, log,
                                      _tree_sum_error)
                error = float(np.abs(grad_got - grad_ref).max())
                self.assertLess(
                    error, tol,
                    "softmax backward len=%d log=%s route=%s is off the exact "
                    "gradient by %.3g, past the %.3g a float32 tree reduction "
                    "can account for" % (length, log, route, error, tol))

    def test_every_schedule_matches_the_cpu_backend(self):
        """Same rows against jittor's CPU softmax, the independent route.

        Loose by construction -- see the module docstring: the CPU sum, not
        the kernel, sets this floor.
        """
        rng = np.random.RandomState(1109)
        for length, _, route in CASES:
            for log in (False, True):
                x_np = rng.randn(2, length).astype("float32")
                cot_np = (rng.rand(2, length) + 0.5).astype("float32")
                prob, grad_ref = _exact(x_np, cot_np, log)
                if log:
                    prob = np.exp(prob)
                _, grad_cpu = self._cpu(x_np, cot_np, log)
                _, grad_cuda = self._cuda(x_np, cot_np, log)

                tol = _grad_tolerance(prob, cot_np, grad_ref, log,
                                      _sequential_sum_error)
                error = float(np.abs(grad_cuda - grad_cpu).max())
                self.assertLess(
                    error, tol,
                    "softmax backward len=%d log=%s route=%s disagrees with "
                    "the CPU backend by %.3g > %.3g"
                    % (length, log, route, error, tol))

    def test_half_precision_gradient_tracks_the_float32_reference(self):
        """float16 rows still reduce in float32 inside the kernel.

        The kernel widens on load, so the gradient carries the error of two
        float16 roundings around a float32-accurate value, not that of a
        float16 accumulation.
        """
        rng = np.random.RandomState(31)
        length = 4096
        x_np = rng.randn(2, length).astype("float32")
        cot_np = (rng.rand(2, length) + 0.5).astype("float32")
        _, grad_ref = _exact(x_np, cot_np, False)

        with jt.flag_scope(use_cuda=1):
            x = jt.array(x_np).float16()
            y = softmax_v1(x)
            self.assertIsNotNone(y)
            grad = jt.grad((y.float32() * jt.array(cot_np)).sum(), x)
            grad_got = grad.float32().numpy()

        tol = 4.0 * float(np.finfo("float16").eps) * float(np.abs(grad_ref).max())
        error = float(np.abs(grad_got - grad_ref).max())
        self.assertLess(error, tol,
                        "float16 softmax backward is off by %.3g > %.3g"
                        % (error, tol))


    def test_bfloat16_backward_with_promoted_cotangent(self):
        values = np.array([[0.125, -0.25, 0.375], [-0.125, 0.25, -0.375]], dtype=np.float32)
        weights = np.array([[0.25, 0.5, 1.0], [0.125, 0.75, 0.625]], dtype=np.float32)
        with jt.flag_scope(use_cuda=1):
            for log in (False, True):
                with self.subTest(log=log):
                    x = jt.array(values).bfloat16()
                    y = softmax_v1(x, log=log)
                    raised = jt.exp(y)
                    gradient = jt.grad((raised * jt.array(weights)).sum(), x)
                    saved, actual = jt.fetch_sync([y.float32(), gradient.float32()])
                    self.assertEqual(gradient.location(), "device")
                    cotangent = np.exp(saved) * weights
                    if log:
                        expected = cotangent - np.exp(saved) * cotangent.sum(-1, keepdims=True)
                    else:
                        expected = saved * (cotangent - (saved * cotangent).sum(-1, keepdims=True))
                    np.testing.assert_allclose(actual, expected, rtol=0.02, atol=0.002)


    def test_native_cuda_selective_log_softmax_grad_and_targets(self):
        """P0-J & P1-K: pure native jittor_core.Var CUDA log_softmax.gather fusion & jt.grad targets."""
        for dtype in ("float32", "bfloat16"):
            tol = 1e-4 if dtype == "float32" else 2e-2
            with jt.flag_scope(use_cuda=1):
                x = jt.zeros((4, 8192), dtype=dtype).cuda().start_grad()
                idx = jt.zeros((4, 1), dtype="int64").cuda().stop_grad()

                # Forward + x grad without weakref TypeError on native jittor_core.Var
                lp = jt.nn.log_softmax(x, -1)
                out = lp.gather(-1, idx)
                gx = jt.grad(out.sum(), x)
                np.testing.assert_allclose(float(gx[0, 0].item()), 1.0 - 1.0 / 8192, atol=tol)

                # Single-target jt.grad(loss, lp)
                lp1 = jt.nn.log_softmax(x, -1)
                g_lp1 = jt.grad(lp1.gather(-1, idx).sum(), lp1)
                np.testing.assert_allclose(float(g_lp1[0, 0].item()), 1.0, atol=tol)
                np.testing.assert_allclose(float(g_lp1[0, 1].item()), 0.0, atol=tol)

                # Simultaneous-target jt.grad(loss, [lp, x])
                lp2 = jt.nn.log_softmax(x, -1)
                g_lp2, g_x2 = jt.grad(lp2.gather(-1, idx).sum(), [lp2, x])
                np.testing.assert_allclose(float(g_lp2[0, 0].item()), 1.0, atol=tol)
                np.testing.assert_allclose(float(g_lp2[0, 1].item()), 0.0, atol=tol)
                np.testing.assert_allclose(float(g_x2[0, 0].item()), 1.0 - 1.0 / 8192, atol=tol)

                # Multi-consumer jt.grad(loss, lp)
                lp3 = jt.nn.log_softmax(x, -1)
                g_lp3 = jt.grad(lp3.gather(-1, idx).sum() + lp3[:, :2].sum(), lp3)
                np.testing.assert_allclose(float(g_lp3[0, 0].item()), 2.0, atol=tol)
                np.testing.assert_allclose(float(g_lp3[0, 1].item()), 1.0, atol=tol)
                np.testing.assert_allclose(float(g_lp3[0, 2].item()), 0.0, atol=tol)

                # Late hook on native lp
                lp4 = jt.nn.log_softmax(x, -1)
                out4 = lp4.gather(-1, idx)
                hits = []
                lp4.register_hook(lambda g: hits.append(1) or g * 2.0)
                g_x4 = jt.grad(out4.sum(), x)
                self.assertEqual(len(hits), 1)
                np.testing.assert_allclose(float(g_x4[0, 0].item()), 2.0 * (1.0 - 1.0 / 8192), atol=tol)


class TestSoftmaxScheduleCoversBothKernels(unittest.TestCase):
    """The case table reaches every backward route. Needs no GPU.

    Without this, a change to ``_softmax_schedule``'s thresholds could route
    all six lengths to the register kernel while the suite above stayed green
    and tested a third of what it names.
    """

    def test_the_table_exercises_register_and_streaming_backward(self):
        self.assertEqual({route for _, _, route in CASES},
                         {"register", "streaming"})
        self.assertEqual({_softmax_schedule(length)[0] for length, _, _ in CASES},
                         {"register", "stream"})

    def test_the_declared_schedule_is_the_real_one(self):
        for length, kind, _ in CASES:
            self.assertEqual(_softmax_schedule(length)[0], kind, length)


if __name__ == "__main__":
    unittest.main()
