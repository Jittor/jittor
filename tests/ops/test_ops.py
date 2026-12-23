# ***************************************************************
# Copyright (c) 2023 Jittor. All Rights Reserved.
# This file is subject to the terms and conditions defined in
# file 'LICENSE.txt', which is part of this source code package.
# ***************************************************************
"""Generic operator tests driven by ``op_db`` -- modeled on PyTorch's ``test_ops.py``.

One registry (``common_methods_invocations.op_db``), expanded by
``instantiate_device_type_tests`` over every device and dtype, yields the same two
batteries PyTorch runs on every operator:

  * :class:`TestCommon` -- forward output vs the op's INDEPENDENT numpy reference,
    on every device the build has (cpu / cuda / npu). A green test means jittor
    matches numpy, not itself.
  * :class:`TestGradients` -- ``gradcheck`` / ``gradgradcheck`` (numerical vs
    analytical Jacobian) in float64 on CPU. Because the forward is already pinned to
    numpy, a correct gradcheck transitively proves the backward matches torch -- and
    a wrong derivative (stubbed-to-zero, wrong-axis, dropped contribution) fails
    loudly. This is the layer that ends the suite's "forward-only" epidemic: every
    op in the registry gets a backward test for free.

Run::

    python -m pytest tests/ops/test_ops.py                       # all ops, all devices
    python -m pytest tests/ops/test_ops.py -k exp                # just exp
    JITTOR_TEST_DEVICES=cpu python -m pytest tests/ops/test_ops.py
"""
import unittest

import jittor as jt

from _helpers import common as cu
from _helpers.common import JittorTestCase, to_numpy, float64
from _helpers.device_types import (
    instantiate_device_type_tests, ops, OpDTypes,
)
from opinfo.database import error_op_db, op_db
from _helpers.gradcheck import gradcheck, gradgradcheck, GradcheckError


def _maybe_np(x):
    return to_numpy(x) if isinstance(x, jt.Var) else x


def _is_float_var(v):
    return isinstance(v, jt.Var) and cu.is_floating(str(v.dtype))


def _diff_plan(sample):
    """Return (flat_args, positions_of_differentiable_float_Vars)."""
    flat = [sample.input, *sample.args]
    diff_pos = [i for i, v in enumerate(flat) if _is_float_var(v)]
    return flat, diff_pos


class TestCommon(JittorTestCase):
    """Forward output equals the op's numpy reference, on every device."""

    @ops(op_db, dtypes=OpDTypes.supported)
    @cu.fp32_reference
    def test_reference(self, device, dtype, op):
        if op.ref is None:
            self.skipTest(f"{op.full_name}: no numpy reference")
        n = 0
        for sample in op.sample_inputs(device, dtype):
            actual = op.op(sample.input, *sample.args, **sample.kwargs)
            # some ops (max/min with dim) return a namedtuple; compare the values
            if hasattr(actual, "values") and not isinstance(actual, jt.Var):
                actual = actual.values
            expected = op.ref(_maybe_np(sample.input),
                              *[_maybe_np(a) for a in sample.args],
                              **sample.kwargs)
            tol = op.reference_tol or (None, None)
            self.assertEqual(actual, expected, atol=tol[0], rtol=tol[1],
                             msg=f"{op.full_name} forward [{device}/{dtype}] sample#{n}")
            n += 1
        self.assertGreater(n, 0, f"{op.full_name}: no samples produced")


class TestGradients(JittorTestCase):
    """Backward correctness via gradcheck/gradgradcheck (float64, CPU).

    The CPU pin lives on the ``instantiate_device_type_tests`` call below, not on
    the individual methods. A per-method ``@onlyCPU`` only filters methods out of
    whatever classes the *session* asked for, so under ``JITTOR_TEST_DEVICES=cuda``
    it produced an empty ``TestGradientsCUDA`` and no CPU class at all -- zero
    backward cases, reported green.
    """

    @ops(op_db, dtypes=OpDTypes.none)
    def test_gradcheck(self, device, dtype, op):
        if not op.supports_autograd:
            self.skipTest(f"{op.full_name}: supports_autograd=False")
        ran = 0
        for sample in op.sample_inputs(device, float64, requires_grad=True):
            flat, diff_pos = _diff_plan(sample)
            if not diff_pos:
                continue
            diff_inputs = [flat[i] for i in diff_pos]

            def fn(*diffs, flat=flat, diff_pos=diff_pos, sample=sample, op=op):
                full = list(flat)
                for p, v in zip(diff_pos, diffs):
                    full[p] = v
                out = op.op(full[0], *full[1:], **sample.kwargs)
                if hasattr(out, "values") and not isinstance(out, jt.Var):
                    out = out.values
                return out

            try:
                gradcheck(fn, diff_inputs, nondet_tol=op.gradcheck_nondet_tol)
            except GradcheckError as e:
                self.fail(f"{op.full_name} gradcheck failed (sample#{ran}):\n{e}")
            ran += 1
        if ran == 0:
            self.skipTest(f"{op.full_name}: no differentiable samples")

    @ops(op_db, dtypes=OpDTypes.none)
    def test_gradgradcheck(self, device, dtype, op):
        if not op.supports_autograd or not op.supports_gradgrad:
            self.skipTest(f"{op.full_name}: supports_gradgrad=False")
        ran = 0
        for sample in op.sample_inputs(device, float64, requires_grad=True):
            flat, diff_pos = _diff_plan(sample)
            if not diff_pos:
                continue
            diff_inputs = [flat[i] for i in diff_pos]

            def fn(*diffs, flat=flat, diff_pos=diff_pos, sample=sample, op=op):
                full = list(flat)
                for p, v in zip(diff_pos, diffs):
                    full[p] = v
                out = op.op(full[0], *full[1:], **sample.kwargs)
                if hasattr(out, "values") and not isinstance(out, jt.Var):
                    out = out.values
                return out

            try:
                gradgradcheck(fn, diff_inputs, nondet_tol=op.gradcheck_nondet_tol)
            except GradcheckError as e:
                self.fail(f"{op.full_name} gradgradcheck failed (sample#{ran}):\n{e}")
            ran += 1
        if ran == 0:
            self.skipTest(f"{op.full_name}: no differentiable samples")


class TestErrorInputs(JittorTestCase):
    """Invalid calls raise the exception type and message declared by OpInfo."""

    @ops(error_op_db, dtypes=OpDTypes.any_one)
    def test_errors(self, device, dtype, op):
        cases = op.error_inputs(device, dtype)
        self.assertGreater(len(cases), 0, f"{op.full_name}: no error inputs produced")
        for index, error_input in enumerate(cases):
            sample = error_input.sample_input
            with self.assertRaisesRegex(
                    error_input.error_type, error_input.error_regex,
                    msg=f"{op.full_name} error sample#{index}"):
                result = op.op(sample.input, *sample.args, **sample.kwargs)
                if isinstance(result, jt.Var):
                    result.sync()


def test_opinfo_error_input_coverage_exceeds_fifteen_percent():
    coverage = len(error_op_db) / len(op_db)
    assert coverage > 0.15, (
        f"OpInfo error-input coverage is {coverage:.1%}; expected >15% "
        f"({len(error_op_db)}/{len(op_db)})"
    )


instantiate_device_type_tests(TestCommon, globals())
# gradcheck compares a float64 numerical Jacobian against the analytical one; the
# derivative formula it checks is device-independent, and float64 is the only
# precision in which the comparison is meaningful. Pinning it to CPU here (rather
# than per method) is what makes it survive an accelerator session's device
# selection instead of vanishing into an empty class.
instantiate_device_type_tests(TestGradients, globals(), only_for=("cpu",))
instantiate_device_type_tests(TestErrorInputs, globals(), only_for=("cpu",))


if __name__ == "__main__":
    unittest.main(verbosity=2)
