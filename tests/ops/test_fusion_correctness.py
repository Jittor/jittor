# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Fusion-compiler numerical correctness — fused vs unfused vs numpy.

Jittor *is* a fusion compiler: it merges chains of meta-operators into single JIT
kernels. The audit found the compiler tests only parse log lines ("kernel fused"),
never the *numbers* — so a fused kernel that computes the WRONG value would pass.
This module closes that: for each expression it computes the result with fusion ON
(default) and with fusion OFF (``jt.flag_scope(no_fuse=1)``) and asserts they agree
AND match an independent numpy reference — forward AND backward, on every device.

A fused-vs-unfused divergence isolates a fusion miscompile directly (both are jittor,
only the kernel-merging differs). It also pins specific fusion traps this project
has hit: floating self-comparisons must retain IEEE NaN behavior, and the inf/nan
ternary chain that once segfaulted must remain executable.

Run::  python -m pytest tests/ops/test_fusion_correctness.py
"""
import unittest

import numpy as np
import jittor as jt

from _helpers.common import (
    JittorTestCase, get_all_device_types, use_cuda_for, to_numpy,
)


class TestFusionCorrectness(JittorTestCase):

    def _devices(self, body):
        for d in get_all_device_types():
            with self.subTest(device=d):
                with jt.flag_scope(use_cuda=use_cuda_for(d)):
                    body(d)

    def _fused_unfused(self, build, arrays, ref, *, check_grad=True,
                       atol=1e-5, rtol=1e-5, label=""):
        """Compare build(*Vars) fused vs unfused vs numpy ref, fwd (+bwd)."""
        def compute(no_fuse):
            with jt.flag_scope(no_fuse=no_fuse):
                vs = [jt.array(a, dtype=str(a.dtype)) for a in arrays]
                out = build(*vs)
                fwd = to_numpy(out)
                grads = None
                if check_grad:
                    diff = [v for v in vs if str(v.dtype).startswith("float")]
                    if diff:
                        cot = np.random.RandomState(0).randn(*fwd.shape).astype("float32")
                        grads = [to_numpy(g) for g in jt.grad((out * jt.array(cot)).sum(), diff)]
                return fwd, grads

        f_fused, g_fused = compute(0)
        f_unfused, g_unfused = compute(1)
        # fused == unfused (fusion must not change the value)
        self.assertEqual(f_fused, f_unfused, atol=atol, rtol=rtol,
                         msg=f"{label}: FUSED != UNFUSED forward")
        # fused == numpy (and so unfused too)
        self.assertEqual(f_fused, ref, atol=atol, rtol=rtol,
                         msg=f"{label}: fused forward != numpy")
        if g_fused is not None and g_unfused is not None:
            for k, (a, b) in enumerate(zip(g_fused, g_unfused)):
                self.assertEqual(a, b, atol=atol * 10, rtol=rtol * 10,
                                 msg=f"{label}: FUSED != UNFUSED backward (input {k})")

    # -- long elementwise chain ---------------------------------------------------
    def test_elementwise_chain(self):
        rng = np.random.RandomState(0)
        a0 = rng.randn(4, 5).astype("float32")
        b0 = rng.randn(4, 5).astype("float32")
        c0 = (rng.rand(4, 5).astype("float32") + 0.5)

        def body(dev):
            ref = a0 * b0 + c0 / (a0 + 2.0) - np.exp(b0 * 0.1)
            self._fused_unfused(
                lambda a, b, c: a * b + c / (a + 2.0) - jt.exp(b * 0.1),
                [a0, b0, c0], ref, atol=1e-4, rtol=1e-4, label=f"chain [{dev}]")
        self._devices(body)

    def test_divide_finished_output_survives_denominator_backward(self):
        # The denominator adjoint consumes the already evaluated quotient.
        # Dropping its Python owner must not free backward's saved output.
        import gc

        a0 = np.array([1.25, -2.5, 3.75], dtype="float32")
        b0 = np.array([0.5, 1.25, -2.0], dtype="float32")

        def body(dev):
            for no_fuse in (0, 1):
                for frozen_numerator in (False, True):
                    with self.subTest(device=dev, no_fuse=no_fuse,
                                      frozen_numerator=frozen_numerator):
                        with jt.flag_scope(no_fuse=no_fuse):
                            a, b = jt.array(a0), jt.array(b0)
                            if frozen_numerator:
                                a.stop_grad()
                            quotient = a / b
                            np.testing.assert_allclose(quotient.numpy(), a0 / b0,
                                                       rtol=1e-6, atol=1e-6)
                            loss = quotient.sum()
                            del quotient
                            gc.collect()
                            db = jt.grad(loss, b)
                            np.testing.assert_allclose(db.numpy(), -a0 / b0**2,
                                                       rtol=1e-6, atol=1e-6)
                            ddb = jt.grad(db.sum(), b)
                            np.testing.assert_allclose(ddb.numpy(), 2 * a0 / b0**3,
                                                       rtol=1e-6, atol=1e-6)
                            np.testing.assert_array_equal(a.numpy(), a0)
                            np.testing.assert_array_equal(b.numpy(), b0)
        self._devices(body)

    def test_complex_divide_finished_output_survives_backward(self):
        import gc

        a0 = np.array([1 + 2j, -3 + 0.5j], dtype="complex64")
        b0 = np.array([2 - 0.5j, 1 + 1.5j], dtype="complex64")

        def body(dev):
            for no_fuse in (0, 1):
                with self.subTest(device=dev, no_fuse=no_fuse):
                    with jt.flag_scope(no_fuse=no_fuse):
                        a, b = jt.array(a0), jt.array(b0)
                        quotient = a / b
                        np.testing.assert_allclose(quotient.numpy(), a0 / b0,
                                                   rtol=1e-6, atol=1e-6)
                        loss = quotient.real.sum()
                        del quotient
                        gc.collect()
                        da, db = jt.grad(loss, [a, b])
                        np.testing.assert_allclose(da.numpy(), np.conj(1 / b0),
                                                   rtol=1e-6, atol=1e-6)
                        np.testing.assert_allclose(db.numpy(), np.conj(-a0 / b0**2),
                                                   rtol=1e-6, atol=1e-6)
                        np.testing.assert_array_equal(a.numpy(), a0)
                        np.testing.assert_array_equal(b.numpy(), b0)
        self._devices(body)

    # -- reduce + broadcast + binary fused (normalization pattern) ----------------
    def test_reduce_broadcast_fused(self):
        rng = np.random.RandomState(1)
        x0 = rng.randn(3, 6).astype("float32")
        w0 = rng.randn(6).astype("float32")
        b0 = rng.randn(6).astype("float32")

        def body(dev):
            mean = x0.mean(1, keepdims=True)
            var = x0.var(1, keepdims=True)
            ref = (x0 - mean) / np.sqrt(var + 1e-5) * w0 + b0
            def build(x, w, b):
                m = x.mean(1, keepdims=True)
                v = ((x - m) ** 2).mean(1, keepdims=True)
                return (x - m) / jt.sqrt(v + 1e-5) * w + b
            self._fused_unfused(build, [x0, w0, b0], ref,
                                atol=1e-4, rtol=1e-4, label=f"norm-fuse [{dev}]")
        self._devices(body)

    # -- comparison + where fused -------------------------------------------------
    def test_where_fused(self):
        rng = np.random.RandomState(2)
        a0 = rng.randn(5, 5).astype("float32")
        b0 = rng.randn(5, 5).astype("float32")

        def body(dev):
            ref = np.where(a0 > b0, a0 * 2.0, b0 - 1.0).astype("float32")
            self._fused_unfused(
                lambda a, b: jt.ternary(a > b, a * 2.0, b - 1.0),
                [a0, b0], ref, atol=1e-5, rtol=1e-5, label=f"where-fuse [{dev}]")
        self._devices(body)

    # -- §4-B trap: comparisons must retain IEEE NaN semantics -----------------
    def test_float_comparisons_with_nan(self):
        x0 = np.array([1.0, np.nan, 3.0, np.inf, -2.0], dtype="float32")
        y0 = np.array([2.0, np.nan, 3.0, np.inf, -3.0], dtype="float32")
        comparisons = (
            ("equal", lambda x, y: x == y, np.equal),
            ("not_equal", lambda x, y: x != y, np.not_equal),
            ("less", lambda x, y: x < y, np.less),
            ("less_equal", lambda x, y: x <= y, np.less_equal),
            ("greater", lambda x, y: x > y, np.greater),
            ("greater_equal", lambda x, y: x >= y, np.greater_equal),
        )

        def body(dev):
            for name, compare, np_compare in comparisons:
                with self.subTest(device=dev, comparison=name, inputs="same"):
                    self._fused_unfused(
                        lambda x, compare=compare: compare(x, x),
                        [x0], np_compare(x0, x0), check_grad=False,
                        label=f"{name} same-Var [{dev}]",
                    )
                with self.subTest(device=dev, comparison=name, inputs="distinct"):
                    self._fused_unfused(
                        compare, [x0, y0], np_compare(x0, y0), check_grad=False,
                        label=f"{name} distinct-Var [{dev}]",
                    )
        self._devices(body)

    # -- the inf/nan ternary chain that once segfaulted (must compute, not crash) --
    def test_inf_nan_ternary_chain(self):
        x0 = np.array([1.0, np.inf, -np.inf, 5.0, -7.0], dtype="float32")

        def body(dev):
            ref = np.where(np.isinf(x0), np.zeros_like(x0), x0).astype("float32")
            self._fused_unfused(
                lambda x: jt.ternary(jt.isinf(x), jt.zeros_like(x), x),
                [x0], ref, check_grad=False, label=f"inf-nan ternary [{dev}]")
        self._devices(body)

    # -- cumulative + elementwise fused -------------------------------------------
    def test_cumsum_fused(self):
        x0 = np.random.RandomState(3).randn(3, 5).astype("float32")

        def body(dev):
            ref = np.cumsum(x0, axis=1) * 2.0 + 1.0
            self._fused_unfused(
                lambda x: jt.cumsum(x, dim=1) * 2.0 + 1.0,
                [x0], ref, atol=1e-4, rtol=1e-4, label=f"cumsum-fuse [{dev}]")
        self._devices(body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
